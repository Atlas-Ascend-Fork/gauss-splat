# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# FastGS runner: extends the upstream rasterization Runner with the FastGS
# training pipeline (tile sampling attrs, VCD statistics, tile-sampling-aware
# loss rescale, sparse-opt gating, periodic VCP prune, resolution schedule).
# The upstream rasterization/runner.py is left untouched.
# Regenerated against the post-refactor baseline (rasterize API w/ CameraData).

import json
import sys
import time
from types import SimpleNamespace

import imageio
import numpy as np
import torch
import torch_npu
import torch.nn.functional as F
import tqdm
import yaml

from gsplat.utils import save_ply
from rasterization.runner import Runner, is_arch35, _to_CN2
from rasterization.utils import SSIM
from fastgs_style.dataset import MultiScaleDataset
from gauss_splat import fused_ssim
from gauss_splat import CameraData
from gauss_splat import ConfigData
from gauss_splat import ConfigExtra


class FastGSRunner(Runner):
    def __init__(self, local_rank: int, world_rank, world_size: int, cfg):
        super().__init__(local_rank, world_rank, world_size, cfg)
        # FastGS post-phase start step, computed in train() when sparse-opt or
        # periodic VCP is on (None = post-phase features disabled). Sparse-opt
        # gating and periodic VCP only act on steps after it.
        self._fastgs_post_start = None
        # FastGS VCD per-Gaussian accumulators, refreshed on any structural
        # change (densify, VCP removal, scale switch):
        #   _vcd_sum[i] = accumulated normalized pixel error sampled at Gaussian i
        #   _vcd_cnt[i] = number of views that actually rendered it
        #   _vcd_hi[i]  = number of views where sampled error > err_thresh
        #   _vcd_cap    = Gaussian count the buffers were allocated for
        # None = stale; lazily reallocated at the next VCD step.
        self._vcd_sum = None
        self._vcd_cnt = None
        self._vcd_hi = None
        self._vcd_cap = 0
        self._vcd_no_map_warned = False

    def train(self):
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        camera_depth = {}
        # Dump cfg.
        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps

        # FastGS post-phase setup: when sparse-opt or periodic VCP is on,
        # clamp the densify window to the post-phase start
        self._fastgs_post_start = None
        _adc_ready = (cfg.densify and self.strategy is not None
                      and self.strategy_name == "adc")
        if _adc_ready and (cfg.fastgs_sparse_opt or cfg.fastgs_vcp_every > 0):
            _ps = (int(cfg.fastgs_post_start)) if cfg.fastgs_post_start > 0 else int(0.5 * max_steps)
            self.strategy.refine_stop_iter = min(self.strategy.refine_stop_iter, _ps)
            self._fastgs_post_start = self.strategy.refine_stop_iter
            if self.world_rank == 0:
                print(f"[FastGS] post phase start={self._fastgs_post_start} "
                      f"(growth stops; sparse-opt/VCP active after)")

        init_step = 0

        schedulers = [
            # means has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]


        # FastGS resolution schedule: pre-build every downsampled train set once,
        # before timing starts. res_schedule="full" keeps exactly the upstream path.
        train_scales = sorted(
            {self._train_res_scale(step, max_steps) for step in range(max_steps)},
            reverse=True,
        )
        train_datasets = {1: self.trainset}
        for scale in train_scales:
            if scale == 1:
                continue
            scaled_set = MultiScaleDataset(
                self.parser,
                split="train",
                patch_size=cfg.patch_size,
                load_depths=cfg.depth_loss,
                scale=scale,
            )
            precompute_s = scaled_set.precompute_cache()
            print(
                f"[RES_CACHE] scale=1/{scale} images={len(scaled_set)} "
                f"precompute={precompute_s:.2f}s",
                flush=True,
            )
            train_datasets[scale] = scaled_set

        trainloaders = {
            scale: torch.utils.data.DataLoader(
                train_set,
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=4,
                persistent_workers=True,
                pin_memory=True,
            )
            for scale, train_set in train_datasets.items()
        }
        trainloader_iters = {scale: iter(loader) for scale, loader in trainloaders.items()}
        current_train_scale = None
        trainloader_iter = None

        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            # FastGS resolution schedule: switch loader when the scale changes
            train_scale = self._train_res_scale(step, max_steps)
            if train_scale != current_train_scale:
                current_train_scale = train_scale
                trainloader_iter = trainloader_iters[train_scale]
                camera_depth.clear()
                # pixel error magnitudes change with resolution; reset VCD
                # accumulators so each scale window accumulates self-consistently
                if cfg.fastgs_vcd:
                    self._vcd_sum = None
                    self._vcd_cnt = None
                    self._vcd_hi = None
                if world_rank == 0:
                    print(f"[RES_SCHEDULE] step={step} scale=1/{train_scale}", flush=True)

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloaders[train_scale])
                data = next(trainloader_iter)

            camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)  # [1, 4, 4]
            Ks = data["K"].to(device)  # [1, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [1, H, W, 3]
            image_ids = data["image_id"].to(device)
            if cfg.depth_loss:
                points = data["points"].to(device)  # [1, M, 2]
                depths_gt = data["depths"].to(device)  # [1, M]

            height, width = pixels.shape[1:3]
            render_mode = "RGB+ED" if cfg.depth_loss else "RGB"
            # sh schedule
            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            if self.cfg.profiling and step == 0:
                self.profiler.start()
            camera = CameraData(
                width=width,
                height=height,
                w2c=torch.linalg.inv(camtoworlds),
                ks=Ks
            )
            config = ConfigData(
                sh_degree=sh_degree_to_use,
                tile_size=self.cfg.tile_size,
                channel_first=self.cfg.is_channel_first,
                render_mode=render_mode,
                # FastGS compact-box factor: kernel-side tile-coverage shrink
                # (misuse degrades quality gracefully, loss stays valid)
                bbox_mult=cfg.fastgs_bbox_mult,
            )
            # Tile sampling is opt-in via ConfigExtra: skipped tiles' pixels
            # are undefined, and the loss block below compensates (GT-fill +
            # rescale by the realized ratio). ConfigData alone can never
            # enable partial rendering, protecting unmodified upstream callers.
            renders, render_depth, render_alphas, info =\
                self.raserizer.ascend_rasterize_splats(
                    self.splats, camera, config,
                    config_extra=ConfigExtra(tile_sample_ratio=float(cfg.tile_sample_ratio)),
                )
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, render_depth

            # FastGS VCD (View-Coherent Densification): each step, sample the
            # min-max normalized pixel error at every Gaussian center and
            # accumulate it across views. Produces two signals consumed by
            # FastGSADCStrategy via strategy_state:
            #   vcd_ok[i]    Gaussian i was high-error in >= vcd_min_count views
            #                -> gates dupli/split in _grow_gs
            #   vcd_imp_n[i] min-max normalized mean error at Gaussian i
            #                -> weights the budgeted prune in _prune_gs
            _vcd_post = cfg.fastgs_vcp_every > 0
            _adc_vcd_ready = (cfg.densify and self.strategy is not None
                              and self.strategy_name == "adc")
            _vcd_window = (self.strategy.refine_start_iter <= step
                           and (step < self.strategy.refine_stop_iter or _vcd_post))
            if cfg.fastgs_vcd and _adc_vcd_ready and _vcd_window:
                with torch.no_grad():
                    n_cur = self.splats["means"].shape[self._n_dim]
                    # (Re)allocate after a reset (scale switch / VCP cycle end)
                    # or when densify/VCP changed the Gaussian count.
                    if self._vcd_sum is None or self._vcd_cap != n_cur:
                        self._vcd_sum = torch.zeros(n_cur, device=device)
                        self._vcd_cnt = torch.zeros(n_cur, device=device)
                        self._vcd_hi = torch.zeros(n_cur, device=device)
                        self._vcd_cap = n_cur
                    # pixel-level mask from tile sampling: True = pixel belongs
                    # to a tile rendered this step (None = sampling off)
                    _tsm_v = info.get("tile_sample_mask")
                    _c_vcd = colors.detach()
                    # skipped tiles carry garbage rendered pixels; replace them
                    # with GT so their error is exactly 0 (excluded from stats)
                    if _tsm_v is not None:
                        _c_vcd = torch.where(_tsm_v.unsqueeze(0).unsqueeze(-1), _c_vcd, pixels)
                    err = (_c_vcd - pixels).abs().mean(-1)
                    _mn, _mx = err.min(), err.max()
                    err = (err - _mn) / (_mx - _mn + 1e-12)
                    # Gaussian centers of this view, [2, N] (C-first), in pixels
                    m2 = info["means2d"][0, 0]
                    # packed id of each Gaussian that survived projection + tile
                    # sampling; maps rows below to global Gaussian ids (None on
                    # arch22 kernels -> stats skipped, warn once)
                    gaussian_ids = info.get("gaussian_ids")
                    if gaussian_ids is not None:
                        # number of Gaussians visible in this view
                        nvis = gaussian_ids.numel()
                        # per-Gaussian projection filter, 1.0 = in frustum
                        vis = (info["proj_filter"][0, 0] > 0).to(torch.float32)
                        img_h, img_w = pixels.shape[1:3]
                        # Gaussian pixel coords -> grid_sample's [-1, 1] space
                        gnx = 2.0 * m2[0, :nvis] / max(img_w - 1, 1) - 1.0
                        gny = 2.0 * m2[1, :nvis] / max(img_h - 1, 1) - 1.0
                        grid = torch.stack([gnx, gny], -1).view(1, nvis, 1, 2)
                        # bilinear-sample the normalized error at each Gaussian center
                        samp = F.grid_sample(err.view(1, 1, img_h, img_w), grid, align_corners=True,
                                             mode="bilinear", padding_mode="zeros").view(nvis)
                        vis_c = vis[gaussian_ids]
                        if _tsm_v is not None:
                            # a Gaussian whose center lands in a skipped tile has
                            # samp == 0; drop it so only actually-rendered
                            # Gaussians contribute to the statistics
                            vis_c = vis_c * (samp > 0).to(torch.float32)
                        # accumulate per view (all weighted by vis_c): sampled
                        # error, rendered-step count, high-error-step count
                        self._vcd_sum.index_add_(0, gaussian_ids, samp * vis_c)
                        self._vcd_cnt.index_add_(0, gaussian_ids, vis_c)
                        self._vcd_hi.index_add_(0, gaussian_ids,
                                                (samp > cfg.fastgs_err_thresh).to(torch.float32) * vis_c)
                    elif not self._vcd_no_map_warned:
                        self._vcd_no_map_warned = True
                        print("[VCD] gaussian_ids unavailable, error stats skipped")
                    # refresh the strategy signals on each refine boundary
                    # inside the densify window
                    if (gaussian_ids is not None
                            and step < self.strategy.refine_stop_iter
                            and step % self.strategy.refine_every == 0):
                        imp = self._vcd_sum / self._vcd_cnt.clamp_min(1)
                        self.strategy_state["vcd_ok"] = self._vcd_hi >= cfg.fastgs_vcd_min_count
                        _mn, _mx = imp.min(), imp.max()
                        self.strategy_state["vcd_imp_n"] = (imp - _mn) / (_mx - _mn + 1e-12)

            if cfg.densify:
                self.strategy.step_pre_backward(
                    self.splats, self.optimizers, self.strategy_state, step, info
                )

            # loss. Under tile sampling: skipped tiles hold garbage pixels, so
            # fill them with GT (their per-pixel error becomes 0) and divide
            # the image-mean L1 by the realized sampling ratio, restoring the
            # full-image loss scale (unbiased gradient magnitude).
            _tsm = info.get("tile_sample_mask") if info is not None else None
            if _tsm is not None:
                _r = float(info.get("tile_sample_ratio_eff", cfg.tile_sample_ratio))
                _m = _tsm.unsqueeze(0).unsqueeze(-1)
                colors_loss = torch.where(_m, colors, pixels)
                l1loss = F.l1_loss(colors_loss, pixels) / max(_r, 1e-3)
            else:
                colors_loss = colors
                l1loss = F.l1_loss(colors, pixels)
            ssim_call, wnd_size = (fused_ssim, 11) if is_arch35() else (SSIM.ssim, 7)
            ssimloss = 1.0 - ssim_call(
                colors_loss.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), window_size=wnd_size
            )
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
            if cfg.depth_loss:
                # query depths from depth map
                points = torch.stack(
                    [
                        points[:, :, 0] / (width - 1) * 2 - 1,
                        points[:, :, 1] / (height - 1) * 2 - 1,
                    ],
                    dim=-1,
                )  # normalize to [-1, 1]
                grid = points.unsqueeze(2)  # [1, M, 1, 2]
                depths_sample = F.grid_sample(
                    depths.permute(0, 3, 1, 2), grid, align_corners=True
                )  # [1, 1, M, 1]
                depths_sample = depths_sample.squeeze(3).squeeze(1)  # [1, M]
                # calculate loss in disparity space
                disp = torch.where(depths_sample > 0.0,
                    depths_sample if is_arch35() else 1.0 / depths_sample,
                    torch.zeros_like(depths_sample))
                disp_gt = 1.0 / depths_gt  # [1, M]
                depthloss = F.l1_loss(disp, disp_gt) * self.scene_scale
                loss += depthloss * cfg.depth_lambda

            # regularizations
            if cfg.opacity_reg > 0.0:
                loss = (
                    loss
                    + cfg.opacity_reg * torch.abs(torch.sigmoid(self.splats["opacities"])).mean()
                )
            if cfg.scale_reg > 0.0:
                loss = (
                    loss
                    + cfg.scale_reg * torch.abs(torch.exp(self.splats["scales"])).mean()
                )
            if cfg.use_weight_loss and cfg.render_backend == "cbs":
                if step < 8500:
                    camera_depth[image_ids.item()] = depths.detach()
                    depth_used = depths
                else:
                    depth_used = camera_depth.get(image_ids.item(), depths)
                weight = info["weight"]
                weight_inv = weight
                norm_weight = weight_inv / weight_inv.mean().detach()
                depth_inv = depth_used
                depth2 = (depth_inv * depth_inv * depth_inv)
                norm_depth = (depth2 / depth2.mean()).detach()
                supervise_mask = norm_depth < 0.5
                weight_loss = F.l1_loss(norm_depth[supervise_mask] * 0, norm_weight[supervise_mask]) if step > 6500 else torch.tensor(0.0, device=device)
                weight_ratio = 0.1 * loss.detach()
                k_scale_weight = (weight_ratio / weight_loss.detach()).detach()
                loss = loss + (weight_loss * k_scale_weight if weight_loss > weight_ratio else weight_loss)

            loss.backward()

            dstats = None
            if cfg.densify and "view_infos" in info:
                dstats = self.strategy.step_post_backward(
                    self.splats, self.optimizers, self.strategy_state, step, info,
                )
            elif cfg.densify and self.strategy_name == "adc":
                means2d_grad = info["means2d"].grad.permute(0, 1, 3, 2)[0, 0]  # [N,2]
                strategy_info = dict(info)
                strategy_info["means2d"] = SimpleNamespace(grad=means2d_grad)
                strategy_info["radii"] = info["radii"].permute(0, 1, 3, 2)[0, 0]
                strategy_info["proj_filter"] = info["proj_filter"][0, 0]
                dstats = self.strategy.step_post_backward(
                    self.splats,
                    self.optimizers,
                    self.strategy_state,
                    step,
                    strategy_info,
                )
            elif cfg.densify and info["means2d"] is not None and info["means2d"].grad is not None:
                with torch.no_grad():
                    g = _to_CN2(info["means2d"].grad)
                    radii_cn2 = _to_CN2(info["radii"])
                    proxy_m2d = torch.empty_like(g, requires_grad=False)
                    proxy_m2d.grad = g
                    proxy_info = dict(info)
                    proxy_info["means2d"] = proxy_m2d
                    proxy_info["radii"] = radii_cn2
                    dstats = self.strategy.step_post_backward(
                        self.splats, self.optimizers,
                        self.strategy_state, step, proxy_info,
                    )

            if cfg.densify and dstats is not None and dstats["refined"]:
                pbar.write(
                    f"[DENSIFY] rank={world_rank} step={step} "
                    f"strategy={self.strategy_name} "
                    f"before={dstats['before']} removed={dstats['removed']} "
                    f"added={dstats['added']} net={dstats['net']} after={dstats['after']} "
                    f"cap(dup={dstats['dup']} split={dstats['split']} "
                    f"prune={dstats['prune']} capped={dstats['capped']})",
                    file=sys.stderr,
                )
                sys.stderr.flush()
            # densify/VCP changed the Gaussian count -> accumulators stale;
            # drop them, the next VCD step reallocates at the new size
            if cfg.fastgs_vcd and self._vcd_cap != self.splats["means"].shape[self._n_dim]:
                self._vcd_sum = None
                self._vcd_cnt = None
                self._vcd_hi = None
                self._vcd_cap = self.splats["means"].shape[self._n_dim]

            desc = f"loss={loss.item():.3f}| " f"sh degree={sh_degree_to_use}| " f"res=1/{train_scale}| "
            if cfg.depth_loss:
                desc += f"depth loss={depthloss.item():.6f}| "
            pbar.set_description(desc)

            # write images (gt and render)
            if world_rank == 0 and step % 800 == 0:
                canvas = torch.cat([pixels, colors], dim=2).detach().cpu().numpy()
                canvas = canvas.reshape(-1, *canvas.shape[2:])
                imageio.imwrite(
                    f"{self.render_dir}/train_rank{self.world_rank}.png",
                    (canvas * 255).astype(np.uint8),
                )

            if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.npu.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                self.writer.add_scalar("train/num_GS", self.splats["means"].shape[self._n_dim], step)
                self.writer.add_scalar("train/mem", mem, step)
                self.writer.add_scalar("train/res_scale", train_scale, step)
                if cfg.depth_loss:
                    self.writer.add_scalar("train/depthloss", depthloss.item(), step)
                self.writer.flush()

            if (
                cfg.tb_every > 0
                and (step % cfg.tb_every == 0 or step == max_steps - 1)
            ):
                max_n_gaussian = self.strategy.cap_max if cfg.densify else "off"
                pbar.write(
                    f"[GS]step={step} rank={world_rank} "
                    f"num_GS={self.splats['means'].shape[self._n_dim]} "
                    f"max_n_gaussian={max_n_gaussian}",
                    file=sys.stderr,
                )
                sys.stderr.flush()

            # save checkpoint before updating the model
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                mem = torch.npu.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": self.splats["means"].shape[self._n_dim],
                    "res_scale": train_scale,
                }
                print("Step: ", step, stats)
                with open(
                    f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                    "w",
                ) as f:
                    json.dump(stats, f)
                splats_state = self.splats.state_dict()
                if cfg.is_channel_first:
                    from rasterization.utils import to_n_first
                    splats_state = to_n_first(splats_state)
                data = {"step": step, "splats": splats_state}
                torch.save(
                    data, f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
                )
            if (
                step in [i - 1 for i in cfg.ply_steps] or step == max_steps - 1
            ) and cfg.save_ply:
                rgb = None
                save_ply(self.splats, f"{self.ply_dir}/point_cloud_{step}.ply", rgb,
                         is_channel_first=cfg.is_channel_first)

            # FastGS post-phase optimizer gating: once growth stops (_ps), full
            # optimizer steps run only every sparse_opt_every1 steps up to
            # 4/3*_ps, then every sparse_opt_every2 steps; a VCP prune step
            # always coincides with a full optimizer step. Outside the post
            # phase (or with all post features off) every step updates.
            _ps = self._fastgs_post_start
            _vcp_now = (cfg.fastgs_vcd and cfg.fastgs_vcp_every > 0
                        and _ps is not None and step > _ps
                        and step % cfg.fastgs_vcp_every == 0)
            if cfg.fastgs_sparse_opt and _ps is not None and step > _ps:
                _b2 = int(_ps * 4 / 3)
                _every = (cfg.fastgs_sparse_opt_every1 if step <= _b2
                          else cfg.fastgs_sparse_opt_every2)
                _do_step = (step % _every == 0) or _vcp_now
            else:
                _do_step = True
            if _do_step:
                for optimizer in self.optimizers.values():
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()
            # FastGS VCP (periodic post-phase prune): every fastgs_vcp_every
            # steps after the post phase, remove Gaussians that are
            # near-transparent, or whose cycle-normalized mean error stayed
            # high (persistently high-error survivors of the densify window);
            # then start a fresh accumulation window.
            if _vcp_now and self._vcd_sum is not None \
                and self._vcd_sum.numel() == self.splats["means"].shape[self._n_dim]:
                from gsplat.strategy.ops import remove
                with torch.no_grad():
                    opa = torch.sigmoid(self.splats["opacities"].flatten())
                    # imp_n = mean sampled error per view, min-max normalized
                    # over all Gaussians within this accumulation cycle
                    imp = self._vcd_sum / self._vcd_cnt.clamp_min(1)
                    _mn, _mx = imp.min(), imp.max()
                    imp_n = (imp - _mn) / (_mx - _mn + 1e-12)
                    vp = (opa < cfg.fastgs_vcp_opa) | (imp_n > cfg.fastgs_vcp_frac)
                    nvp = int(vp.sum().item())
                    if nvp > 0:
                        remove(params=self.splats, optimizers=self.optimizers,
                               state=self.strategy_state, mask=vp,
                               is_channel_first=cfg.is_channel_first)
                        if self.world_rank == 0:
                            print(f"[VCP] step {step} pruned {nvp} GS ->"
                                  f"{self.splats['means'].shape[self._n_dim]}")
                    # fresh multi-view accumulation window for the next cycle
                    self._vcd_sum = None
                    self._vcd_cnt = None
                    self._vcd_hi = None
                    self._vcd_cap = self.splats["means"].shape[self._n_dim]

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)

            if self.cfg.profiling:
                if step < self.max_profiling_step:
                    self.profiler.step()
                elif step == self.max_profiling_step:
                    self.profiler.stop()
                    exit()

    def _train_res_scale(self, step: int, max_steps: int) -> int:
        """Resolution divisor for the current training step."""
        if self.cfg.res_schedule == "full":
            return 1
        if self.cfg.res_schedule == "half":
            return 2
        if self.cfg.res_schedule == "quarter":
            return 4
        progress = step / max(1, max_steps)
        if self.cfg.res_schedule == "quarter_then_full":
            return 4 if progress < 2.0 / 3.0 else 1
        if self.cfg.res_schedule == "half_then_full":
            return 2 if progress < 2.0 / 3.0 else 1
        if progress < 1.0 / 3.0:
            return 4
        if progress < 2.0 / 3.0:
            return 2
        return 1

