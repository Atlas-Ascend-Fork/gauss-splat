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
from gauss_splat import fused_ssim
from gauss_splat import has_cbs_support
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


def _masked_l1(pred, gt, mask):
    """掩码加权 L1：pred/gt [B,C,H,W]，mask [B,1,H,W]。"""
    denom = mask.sum(dim=(-1, -2)) + 1.0
    numer = ((pred - gt).abs() * mask).sum(dim=(-1, -2))
    return (numer / denom).mean()


def _masked_ssim(img1, img2, mask, window_size=11, sigma=0.75):
    """掩码加权 SSIM：img1/img2 [B,C,H,W]，mask [B,1,H,W]（arch35 fused 实现）。

    FusedSSIM 返回逐通道 ssim_map [B,C,H,W]，numer 已按通道求和，因此 denom
    只需除以掩码像素数（不能再乘通道数，否则会被额外缩小 C 倍）。
    """
    from gauss_splat.ops.fused_ssim import FusedSSIM, make_ssim_weight
    weight = make_ssim_weight(window_size, sigma, img1.device, img1.dtype)
    ssim_map = FusedSSIM.apply(img1.contiguous(), img2.contiguous(),
                               weight, window_size)
    numer = (ssim_map * mask).sum(dim=(-1, -2))
    denom = mask.sum(dim=(-1, -2)) + 1.0
    return (numer / denom).mean()


def _psnr_masked(pred, gt, mask):
    """按图、按通道计算掩码 PSNR（pred/gt [B,C,H,W]，mask [B,1,H,W]）。"""
    mask_sum = mask.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)   # [B,1,1,1]
    mse = ((pred - gt) ** 2 * mask).sum(dim=(2, 3), keepdim=True) / mask_sum  # [B,C,1,1]
    return (10.0 * torch.log10(1.0 / (mse + 1e-9))).mean()


def _collate_with_mask(batch):
    """Collate a training batch that may mix samples with/without a per-image mask.

    只有在全部样本都带 mask 时才把 ``mask`` 拼成 batch；部分缺失或全缺失时
    整个 batch 按无 mask 处理。这样既能支持任意 batch_size，又避免默认
    collate 因 key 不一致报错，并保证整批 bg/alpha 口径一致。
    """
    from torch.utils.data._utils.collate import default_collate
    has_mask = [("mask" in sample) for sample in batch]
    keys = [k for k in batch[0].keys() if k != "mask"]
    out = {k: default_collate([sample[k] for sample in batch]) for k in keys}
    if all(has_mask):
        out["mask"] = default_collate([sample["mask"] for sample in batch])
    return out


def _to_gaussian_data(splats: dict, is_channel_first: bool = False) -> GaussianData:
    colors = splats["sh"]
    if is_channel_first:
        features_dc = colors[:1].contiguous()
        features_sh = colors[1:].contiguous()
    else:
        features_dc = colors[:, :1, :].contiguous()
        features_sh = colors[:, 1:, :].contiguous()
    # CBS extras (absent on 3dgs): `features_do` / `features_ro` carry the Vi SH
    # coefficients (degree-0 / higher orders) and are always created N-first
    # [N, 1, 3] / [N, K-1, 3]; the channel-first path skips the automatic
    # N-first conversion in `rasterize`, so normalise them here.
    features_do = splats.get("features_do", None)
    features_ro = splats.get("features_ro", None)
    if is_channel_first:
        if features_do is not None:
            features_do = features_do.permute(1, 2, 0).contiguous()
        if features_ro is not None:
            features_ro = features_ro.permute(1, 2, 0).contiguous()
    return GaussianData(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"],
        opacities=splats["opacities"],
        features_dc=features_dc,
        features_sh=features_sh,
        features_do=features_do,
        features_ro=features_ro,
        sigma=splats.get("sigma", None),
        weight_background=splats.get("weight_background", None),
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
        self.strategy = None
        self.strategy_state = None

        # Where to dump results.
        os.makedirs(cfg.result_dir, exist_ok=True)
        print(f"[Runner] result_dir: {cfg.result_dir}", flush=True)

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
            mask_dir=cfg.mask_dir if cfg.use_mask else None,
            mask_ext=cfg.mask_ext if cfg.use_mask else "png",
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

        self.raserizer = self._build_rasterizer()

        # Model

        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=self._init_opacity(),
            init_scale=cfg.init_scale,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            sparse_grad=cfg.sparse_grad,
            batch_size=cfg.batch_size,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
            is_channel_first=cfg.is_channel_first,
            **self._create_splats_kwargs(),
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
        self.strategy = None
        if cfg.densify:
            self.strategy, self.strategy_state = self._init_strategy()

        strategy_name = self.strategy.__class__.__name__ if cfg.densify else "off"
        max_n_gaussian = self.strategy.cap_max if cfg.densify else "off"
        print(
            f"[GS]init rank={world_rank} world_size={world_size} "
            f"render-backend={cfg.render_backend} "
            f"num_GS={self.splats['means'].shape[self._n_dim]} "
            f"strategy={strategy_name} "
            f"max_n_gaussian={max_n_gaussian} (cfg.max_n_gaussian={cfg.max_n_gaussian})",
            flush=True,
        )
        if cfg.densify:
            print(
                f"[DENSIFY][config] rank={world_rank} world_size={world_size} "
                f"strategy={strategy_name} "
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


    # ------------------------------------------------------------------
    # Backend hooks. The defaults below are the 3dgs behaviour (the code that
    # used to live inline in __init__/train); `cbs_style.runner.CBSRunner`
    # overrides them for the cube-based-splatting backend.
    # ------------------------------------------------------------------
    def _build_rasterizer(self):
        rasterizer = Rasterizer(self.cfg)
        # One-line proof of which backend the Rasterizer was actually built
        # with (printed once, at construction; CBSRunner does not override
        # this hook, so this is the single dispatch point for both backends).
        print(
            f"[BACKEND] rank={self.world_rank} "
            f"render-backend={self.cfg.render_backend} "
            f"tile_size={self._tile_size()} "
            f"init_opa={self._init_opacity():g} "
            f"channel_first={self.cfg.is_channel_first} "
            f"depth_correct={self.cfg.if_depth_correct} "
            f"cbs_support={has_cbs_support()}",
            flush=True,
        )
        return rasterizer

    def _init_opacity(self) -> float:
        return self.cfg.init_opa

    def _create_splats_kwargs(self) -> dict:
        return {}

    def _tile_size(self) -> int:
        return self.cfg.tile_size

    def _config_data(self, sh_degree: int, render_mode: str, bg_color=None) -> ConfigData:
        # The CBS switches are ignored by the 3dgs pipeline, so they are filled
        # from the config unconditionally and no backend override is needed.
        return ConfigData(
            sh_degree=sh_degree,
            tile_size=self._tile_size(),
            channel_first=self.cfg.is_channel_first,
            render_mode=render_mode,
            bg_color=bg_color,
            render_backend=self.cfg.render_backend,
            if_depth_correct=self.cfg.if_depth_correct,
            use_weight_loss=self.cfg.use_weight_loss,
        )

    def _init_strategy(self):
        """Return (strategy, strategy_state) when densify is enabled."""
        cfg = self.cfg
        strategy = cfg.strategy
        if hasattr(strategy, "set_channel_first"):
            strategy.set_channel_first(cfg.is_channel_first)
        if cfg.max_n_gaussian > 0:
            strategy.cap_max = cfg.max_n_gaussian
        strategy.check_sanity(self.splats, self.optimizers)
        strategy_state = strategy.initialize_state(
            scene_scale=self.scene_scale
        )
        return strategy, strategy_state

    def _strategy_info(self, info):
        """Backend-specific `info` for strategy.step_post_backward; None keeps the
        default adc / generic handling below."""
        return None

    def _extra_loss(self, loss, depths, info, step, image_ids, camera_depth):
        """Backend-specific extra losses; must return the updated loss.

        The 3dgs pipeline has none. The CBS Vi weight supervision lives in
        `cbs_style.runner.CBSRunner._extra_loss`; its gradient reaches the
        Gaussians only when `cube_based_splatting(use_weight_loss=True)` adds
        `v_weight` to the per-pixel weight gradient in the backward kernel.
        """
        return loss

    def _optimizer_step(self, schedulers):
        for optimizer in self.optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for scheduler in schedulers:
            scheduler.step()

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
            collate_fn=_collate_with_mask,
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

            # mask 监督：逐图前景掩码 + 随机背景（GT 与渲染用同一颜色）。
            mask_gt = None
            if cfg.use_mask and "mask" in data:
                mask_gt = data["mask"].to(device).float().unsqueeze(-1)   # [1, H, W, 1]
            bg_color = None
            if cfg.use_mask and mask_gt is not None and cfg.use_random_bg:
                bg_color = torch.rand(3, device=device)

            camera = CameraData(
                width=width,
                height=height,
                w2c=torch.linalg.inv(camtoworlds),
                ks=Ks
            )
            config = self._config_data(sh_degree_to_use, render_mode, bg_color)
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
            mask_alphaloss = None
            if cfg.use_mask and mask_gt is not None:
                # GT 合成：前景为原图，背景替换为随机背景色。
                pixels_gt = pixels * mask_gt
                if bg_color is not None:
                    pixels_gt = pixels_gt + bg_color.view(1, 1, 1, 3) * (1.0 - mask_gt)
                # 颜色/SSIM 用预测 alpha 的 detach 做权重（不是 GT mask）。
                loss_mask = render_alphas.detach().clamp(0.0, 1.0)
                colors_p = colors.permute(0, 3, 1, 2)
                pixels_gt_p = pixels_gt.permute(0, 3, 1, 2)
                loss_mask_p = loss_mask.permute(0, 3, 1, 2)
                l1loss = _masked_l1(colors_p, pixels_gt_p, loss_mask_p)
                if is_arch35():
                    ssimloss = 1.0 - _masked_ssim(
                        colors_p, pixels_gt_p, loss_mask_p, window_size=11)
                else:
                    ssimloss = 1.0 - SSIM.ssim(colors_p, pixels_gt_p)
                # alpha 监督：预测 alpha 对齐 GT mask。
                mask_alphaloss = (render_alphas - mask_gt).abs().mean()
            else:
                pixels_gt = pixels
                l1loss = F.l1_loss(colors, pixels)
                ssim_call, wnd_size = (fused_ssim, 11) if is_arch35() else (SSIM.ssim, 7)
                ssimloss = 1.0 - ssim_call(
                    colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), window_size=wnd_size
                )
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
            if mask_alphaloss is not None:
                loss = loss + cfg.mask_alpha_lambda * mask_alphaloss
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
            loss = self._extra_loss(loss, depths, info, step, image_ids, camera_depth)

            loss.backward()

            dstats = None
            backend_info = self._strategy_info(info) if cfg.densify else None
            if cfg.densify and backend_info is not None:
                dstats = self.strategy.step_post_backward(
                    self.splats, self.optimizers, self.strategy_state, step, backend_info,
                )
            elif cfg.densify and "view_infos" in info:
                dstats = self.strategy.step_post_backward(
                    self.splats, self.optimizers, self.strategy_state, step, info,
                )
            elif cfg.densify:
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

            if cfg.densify and dstats is not None and dstats["refined"]:
                pbar.write(
                    f"[DENSIFY] rank={world_rank} step={step} "
                    f"strategy={self.strategy.__class__.__name__} "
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
                canvas = torch.cat([pixels_gt, colors], dim=2).detach().cpu().numpy()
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
                if mask_alphaloss is not None:
                    self.writer.add_scalar("train/mask_alphaloss", mask_alphaloss.item(), step)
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
            self._optimizer_step(schedulers)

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
        num_images = 0
        skipped_no_mask = 0
        metrics = defaultdict(list)
        for i, data in enumerate(valloader):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            render_mode = "RGB"
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]

            # mask 口径：无 mask 的验证图直接跳过；有 mask 时固定灰度背景。
            mask_gt = None
            if cfg.use_mask:
                if "mask" not in data:
                    skipped_no_mask += 1
                    continue
                mask_gt = data["mask"].to(device).float().unsqueeze(-1)   # [1,H,W,1]
            bg_color = None
            if cfg.use_mask and mask_gt is not None and cfg.use_random_bg:
                bg_color = torch.full((3,), cfg.random_bg_eval_value, device=device)
            if mask_gt is not None:
                pixels_eval = pixels * mask_gt
                if bg_color is not None:
                    pixels_eval = pixels_eval + bg_color.view(1, 1, 1, 3) * (1.0 - mask_gt)
            else:
                pixels_eval = pixels

            torch_npu.npu.synchronize()
            tic = time.time()
            camera = CameraData(
                width=width,
                height=height,
                w2c=torch.linalg.inv(camtoworlds),
                ks=Ks
            )
            config = self._config_data(cfg.sh_degree, render_mode, bg_color)
            colors, depths, alphas, info = self.raserizer.ascend_rasterize_splats(
                self.splats, camera, config
            )
            torch_npu.npu.synchronize()
            ellipse_time += time.time() - tic
            num_images += 1

            colors = torch.clamp(colors, 0.0, 1.0)
            ###  nan
            colors = torch.nan_to_num(colors, nan=0.0, posinf=1e10, neginf=-1e10)

            canvas_list = [pixels_eval, colors]

            if world_rank == 0:
                # write images
                canvas = torch.cat(canvas_list, dim=2).squeeze(0).cpu().numpy()
                canvas = (canvas * 255).astype(np.uint8)
                imageio.imwrite(
                    f"{self.render_dir}/{stage}_step{step}_{i:04d}.png",
                    canvas,
                )

                pixels_p = pixels_eval.permute(0, 3, 1, 2)  # [1, 3, H, W]
                colors_p = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
                metrics["psnr"].append(self.psnr(colors_p, pixels_p))
                metrics["ssim"].append(self.ssim(colors_p, pixels_p))
                metrics["lpips"].append(self.lpips(colors_p, pixels_p))

                if mask_gt is not None:
                    # PSNR_mask 与 IoU/Dice 统一使用 GT mask；按图、按通道计算。
                    mask_gt_p = mask_gt.permute(0, 3, 1, 2).float()
                    metrics["psnr_mask"].append(_psnr_masked(colors_p, pixels_p, mask_gt_p))
                    pred = (alphas > 0.5).float()
                    inter = (pred * mask_gt).sum()
                    union = pred.sum() + mask_gt.sum() - inter
                    metrics["mask_iou"].append(inter / union.clamp_min(1.0))
                    metrics["mask_dice"].append(
                        2.0 * inter / (pred.sum() + mask_gt.sum()).clamp_min(1.0)
                    )

        if world_rank == 0:
            total_render_time = ellipse_time
            if num_images == 0:
                print(
                    f"[eval] no images evaluated (skipped_no_mask={skipped_no_mask})",
                    flush=True,
                )
                return 0.0, 0
            ellipse_time /= num_images

            stats = {k: torch.stack(v).mean().item() for k, v in metrics.items()}
            stats.update(
                {
                    "ellipse_time": ellipse_time,
                    "num_GS": self.splats["means"].shape[self._n_dim],
                }
            )
            msg = (
                f"PSNR: {stats['psnr']:.3f}, SSIM: {stats['ssim']:.4f}, LPIPS: {stats['lpips']:.3f} "
                f"Time: {stats['ellipse_time']:.3f}s/image "
                f"Number of GS: {stats['num_GS']}"
            )
            if "mask_iou" in stats:
                msg += (
                    f", PSNR_mask: {stats['psnr_mask']:.3f}, "
                    f"mask_iou: {stats['mask_iou']:.4f}, "
                    f"mask_dice: {stats['mask_dice']:.4f}"
                )
                if skipped_no_mask:
                    msg += f" (skipped_no_mask={skipped_no_mask})"
            print(msg)
            # save stats as json
            with open(f"{self.stats_dir}/{stage}_step{step:04d}.json", "w") as f:
                json.dump(stats, f)
            # save stats to tensorboard
            for k, v in stats.items():
                self.writer.add_scalar(f"{stage}/{k}", v, step)
            self.writer.flush()
            # ===== [Profiling 修改] 开始：eval 返回 total_render_time =====
            return total_render_time, num_images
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
            collate_fn=_collate_with_mask,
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
            config = self._config_data(cfg.sh_degree, render_mode)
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
            collate_fn=_collate_with_mask,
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
            config = self._config_data(cfg.sh_degree, render_mode)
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
