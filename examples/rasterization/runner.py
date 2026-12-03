# coding=utf-8
# Adapted from
# https://github.com/nerfstudio-project/gsplat/blob/main/examples/simple_trainer.py
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

import json
import os
import sys
import time
import datetime
from collections import defaultdict
from types import SimpleNamespace
from typing import Tuple
import imageio
import numpy as np
import torch
import torch_npu
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import tqdm
import yaml

from datasets.colmap import Dataset, Parser
from rasterization.utils import SSIM, set_random_seed, create_splats_with_optimizers
from gsplat.utils import save_ply
from rasterization.config import Config
from gsplat.strategy import DefaultStrategy
from gauss_splat import fused_ssim
from gauss_splat import Rasterizer as _GSRasterizer
from gauss_splat import GaussianData
from gauss_splat import CameraData
from gauss_splat import ConfigData
from gauss_splat import ConfigExtra


def is_arch35() -> bool:
    """True when the loaded gauss_splat extension was built for Ascend950/A5."""
    try:
        from gauss_splat import gsplat_c

        return bool(getattr(gsplat_c, "use_arch35", False))
    except Exception:
        return False


def _to_CN2(t):
    """Convert means2d gradient / radii to [C, N, 2] format."""
    while t.ndim > 3 and t.shape[0] == 1:
        t = t.squeeze(0)
    if t.ndim == 3 and t.shape[1] in (2, 3) and t.shape[1] < t.shape[2]:
        t = t.permute(0, 2, 1).contiguous()
    elif t.ndim == 2:
        t = t.unsqueeze(0)
    return t


def _to_gaussian_data(splats: dict, is_channel_first: bool = False) -> GaussianData:
    colors = splats["sh"]
    if is_channel_first:
        features_dc = colors[:1].contiguous()
        features_sh = colors[1:].contiguous()
    else:
        features_dc = colors[:, :1, :].contiguous()
        features_sh = colors[:, 1:, :].contiguous()
    return GaussianData(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"],
        opacities=splats["opacities"],
        features_dc=features_dc,
        features_sh=features_sh,
    )


class Rasterizer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._impl = _GSRasterizer()

    def ascend_rasterize_splats(
        self,
        splats: dict,
        camera: CameraData,
        config: ConfigData,
        config_extra: ConfigExtra = ConfigExtra()
    ) -> Tuple:
        gs = _to_gaussian_data(splats, self.cfg.is_channel_first)
        return self._impl.rasterize(
            gs, camera, config, config_extra=config_extra
        )


class Runner:
    """Engine for training and testing."""

    def __init__(
        self, local_rank: int, world_rank, world_size: int, cfg: Config
    ) -> None:
        set_random_seed(42 + local_rank)

        self.cfg = cfg
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"npu:{local_rank}"

        # Densify Strategy
        self.strategy_name = "adc" if is_arch35() else "default"
        self.strategy = None

        # Where to dump results.
        os.makedirs(cfg.result_dir, exist_ok=True)

        # Setup output directories.
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.stats_dir = f"{cfg.result_dir}/stats"
        os.makedirs(self.stats_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        os.makedirs(self.render_dir, exist_ok=True)
        self.ply_dir = f"{cfg.result_dir}/ply"
        os.makedirs(self.ply_dir, exist_ok=True)

        # Tensorboard
        self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")

        # Load data: Training data should contain initial points and colors.
        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
        )
        self.trainset = Dataset(
            self.parser,
            split="train",
            patch_size=cfg.patch_size,
            load_depths=cfg.depth_loss,
        )
        self.valset = Dataset(self.parser, split="val")
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)

        self.raserizer = Rasterizer(cfg)

        # Model

        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            sparse_grad=cfg.sparse_grad,
            batch_size=cfg.batch_size,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
            is_channel_first=cfg.is_channel_first,
        )
        self._n_dim = 1 if cfg.is_channel_first else 0
        print("Model initialized. Number of GS:", self.splats["means"].shape[self._n_dim])

        # Losses & Metrics.
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

        if cfg.lpips_net == "alex":
            self.lpips = LearnedPerceptualImagePatchSimilarity(
                net_type="alex", normalize=True
            ).to(self.device)
        elif cfg.lpips_net == "vgg":
            # The 3DGS official repo uses lpips vgg, which is equivalent with the following:
            self.lpips = LearnedPerceptualImagePatchSimilarity(
                net_type="vgg", normalize=False
            ).to(self.device)
        else:
            raise ValueError(f"Unknown LPIPS network: {cfg.lpips_net}")
            
        # Densification strategy state (only used when cfg.densify=True).
        self.strategy_state = None
        if cfg.densify:
            if self.strategy_name == "adc":
                self.strategy = cfg.strategy
                if hasattr(self.strategy, "set_channel_first"):
                    self.strategy.set_channel_first(cfg.is_channel_first)
                if cfg.max_n_gaussian > 0:
                    self.strategy.cap_max = cfg.max_n_gaussian
                self.strategy.check_sanity(self.splats, self.optimizers)
                self.strategy_state = self.strategy.initialize_state(
                    scene_scale=self.scene_scale
                )
            else:
                self.strategy = DefaultStrategy(
                    prune_opa=cfg.prune_opa,
                    grow_grad2d=cfg.grow_grad2d,
                    refine_start_iter=cfg.refine_start_iter,
                    refine_stop_iter=cfg.refine_stop_iter,
                    refine_every=cfg.refine_every,
                    reset_every=cfg.reset_every,
                    verbose=(world_rank == 0),
                )
                self.strategy.set_channel_first(cfg.is_channel_first)
                if cfg.max_n_gaussian > 0:
                    self.strategy.cap_max = cfg.max_n_gaussian
                self.strategy.check_sanity(self.splats, self.optimizers)
                self.strategy_state = self.strategy.initialize_state(
                    scene_scale=self.scene_scale
                )
        else:
            self.strategy_state = None
            self.strategy = None

        strategy_name = self.strategy_name if cfg.densify else "off"
        max_n_gaussian = self.strategy.cap_max if cfg.densify else "off"
        print(
            f"[GS]init rank={world_rank} world_size={world_size} "
            f"num_GS={self.splats['means'].shape[self._n_dim]} "
            f"strategy={strategy_name} "
            f"max_n_gaussian={max_n_gaussian} (cfg.max_n_gaussian={cfg.max_n_gaussian})",
            flush=True,
        )
        if cfg.densify:
            print(
                f"[DENSIFY][config] rank={world_rank} world_size={world_size} "
                f"strategy={self.strategy_name} "
                f"refine=[{self.strategy.refine_start_iter}-"
                f"{self.strategy.refine_stop_iter}]/{self.strategy.refine_every} "
                f"reset_every={self.strategy.reset_every} "
                f"pause_refine_after_reset={self.strategy.pause_refine_after_reset} "
                f"grow_grad2d={self.strategy.grow_grad2d} "
                f"prune_opa={self.strategy.prune_opa}",
                flush=True,
            )

        if cfg.profiling:
            name = cfg.data_dir.split("/")[-2]
            self.max_profiling_step = 32
            experimental_config = torch_npu.profiler._ExperimentalConfig(
                        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization)
            self.profiler = torch_npu.profiler.profile(
                        activities=[torch_npu.profiler.ProfilerActivity.NPU,    # 采集NPU数据开关
                                    torch_npu.profiler.ProfilerActivity.CPU],    # 采集框架侧数据开关
                        with_stack=True,    # 算子调用栈，Bool类型
                        record_shapes=False,    # 算子的InputShapes和InputTypes，Bool类
                        profile_memory=False,    # 算子的内存占用情况，Bool类型
                        # profile_memory=True,    # 算子的内存占用情况，Bool类型
                        schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=2, 
                                                                skip_first=28),    # 设置不同step的行
                        experimental_config=experimental_config,
                        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                            f"./profiling/{datetime.date.today().strftime('%m-%d')}/{name}_FFF"
                            ))    # 将采集到的性能数据导出为TensorBoard工具支持的格式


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
        init_step = 0

        schedulers = [
            # means has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]


        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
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
                render_mode=render_mode
            )
            renders, render_depth, render_alphas, info =\
                self.raserizer.ascend_rasterize_splats(self.splats, camera, config)
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, render_depth

            if cfg.densify:
                self.strategy.step_pre_backward(
                    self.splats, self.optimizers, self.strategy_state, step, info
                )

            # loss
            l1loss = F.l1_loss(colors, pixels)
            ssim_call, wnd_size = (fused_ssim, 11) if is_arch35() else (SSIM.ssim, 7)
            ssimloss = 1.0 - ssim_call(
                colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), window_size=wnd_size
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

            desc = f"loss={loss.item():.3f}| " f"sh degree={sh_degree_to_use}| "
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

            # optimize
            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)

            if self.cfg.profiling:
                if step < self.max_profiling_step:
                    self.profiler.step()
                elif step == self.max_profiling_step:
                    self.profiler.stop()
                    exit()

    @torch.no_grad()
    def eval(self, step: int, stage: str = "val"):
        """Entry for evaluation."""
        print("Running evaluation...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )
        ellipse_time = 0
        metrics = defaultdict(list)
        for i, data in enumerate(valloader):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            render_mode = "RGB"
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]

            torch_npu.npu.synchronize()
            tic = time.time()
            camera = CameraData(
                width=width,
                height=height,
                w2c=torch.linalg.inv(camtoworlds),
                ks=Ks
            )
            config = ConfigData(
                sh_degree=cfg.sh_degree,
                tile_size=self.cfg.tile_size,
                channel_first=self.cfg.is_channel_first,
                render_mode=render_mode
            )
            colors, depths, alphas, info = self.raserizer.ascend_rasterize_splats(
                self.splats, camera, config
            )
            torch_npu.npu.synchronize()
            ellipse_time += time.time() - tic

            colors = torch.clamp(colors, 0.0, 1.0)
            ###  nan
            colors = torch.nan_to_num(colors, nan=0.0, posinf=1e10, neginf=-1e10)

            canvas_list = [pixels, colors]

            if world_rank == 0:
                # write images
                canvas = torch.cat(canvas_list, dim=2).squeeze(0).cpu().numpy()
                canvas = (canvas * 255).astype(np.uint8)
                imageio.imwrite(
                    f"{self.render_dir}/{stage}_step{step}_{i:04d}.png",
                    canvas,
                )

                pixels_p = pixels.permute(0, 3, 1, 2)  # [1, 3, H, W]
                colors_p = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
                metrics["psnr"].append(self.psnr(colors_p, pixels_p))
                metrics["ssim"].append(self.ssim(colors_p, pixels_p))
                metrics["lpips"].append(self.lpips(colors_p, pixels_p))

        if world_rank == 0:
            total_render_time = ellipse_time
            ellipse_time /= len(valloader)

            stats = {k: torch.stack(v).mean().item() for k, v in metrics.items()}
            stats.update(
                {
                    "ellipse_time": ellipse_time,
                    "num_GS": self.splats["means"].shape[self._n_dim],
                }
            )
            print(
                f"PSNR: {stats['psnr']:.3f}, SSIM: {stats['ssim']:.4f}, LPIPS: {stats['lpips']:.3f} "
                f"Time: {stats['ellipse_time']:.3f}s/image "
                f"Number of GS: {stats['num_GS']}"
            )
            # save stats as json
            with open(f"{self.stats_dir}/{stage}_step{step:04d}.json", "w") as f:
                json.dump(stats, f)
            # save stats to tensorboard
            for k, v in stats.items():
                self.writer.add_scalar(f"{stage}/{k}", v, step)
            self.writer.flush()
            # ===== [Profiling 修改] 开始：eval 返回 total_render_time =====
            return total_render_time, len(valloader)
            # ===== [Profiling 修改] 结束 =====
        return 0.0, 0

    def perf_forward(self, num_steps: int = 10):
        """Forward-only perf mode: run N iterations without backward."""
        cfg = self.cfg
        device = self.device
        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)
        for step in range(num_steps):
            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]
            render_mode = "RGB+ED" if cfg.depth_loss else "RGB"
            camera = CameraData(
                width=width,
                height=height,
                w2c=torch.linalg.inv(camtoworlds),
                ks=Ks
            )
            config = ConfigData(
                sh_degree=cfg.sh_degree,
                tile_size=self.cfg.tile_size,
                channel_first=self.cfg.is_channel_first,
                render_mode=render_mode
            )
            with torch.no_grad():
                renders, render_depth, render_alphas, info =\
                    self.raserizer.ascend_rasterize_splats(self.splats, camera, config)
            torch.npu.synchronize()
            print(f"  [perf_fwd] step {step} done", flush=True)

    def perf_backward(self, num_steps: int = 10):
        """Forward+backward perf mode: run N iterations with loss.backward()."""
        cfg = self.cfg
        device = self.device
        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)
        for step in range(num_steps):
            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]
            render_mode = "RGB+ED" if cfg.depth_loss else "RGB"
            camera = CameraData(
                width=width,
                height=height,
                w2c=torch.linalg.inv(camtoworlds),
                ks=Ks
            )
            config = ConfigData(
                sh_degree=cfg.sh_degree,
                tile_size=self.cfg.tile_size,
                channel_first=self.cfg.is_channel_first,
                render_mode=render_mode
            )
            renders, render_depth, render_alphas, info =\
                self.raserizer.ascend_rasterize_splats(self.splats, camera, config)
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, render_depth
            l1loss = F.l1_loss(colors, pixels)
            if cfg.ssim_lambda > 0.0:
                ssimloss = 1.0 - SSIM.ssim(
                    colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2)
                )
                loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
            else:
                loss = l1loss
            loss.backward()
            torch.npu.synchronize()
            # Zero grads for next iteration
            for opt in self.optimizers.values():
                opt.zero_grad(set_to_none=True)
            print(f"  [perf_bwd] step {step} done, loss={loss.item():.4f}", flush=True)
