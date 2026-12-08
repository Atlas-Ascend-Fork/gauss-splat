# coding=utf-8
# Adapted from
# https://github.com/nerfstudio-project/gsplat/blob/main/examples/simple_trainer.py
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

"""CBS (cube-based splatting) training front-end.

Mirrors the 3dgs two-layer structure of `runner.py`: `Rasterizer` adapts the
training `splats` dict to the package-level `gauss_splat.RasterizerCBS`, and
`RunnerCBS` reuses the 3dgs `Runner` (data loading, losses, checkpointing, eval,
perf modes) with the backend hooks overridden. CBS is A5/arch35 only.
"""

import torch
import torch.nn.functional as F

from gauss_splat import CameraData, ConfigData, RasterizerCBS, has_cbs_support
from gsplat.strategy import CBSADCStrategy
from rasterization.config import INIT_OPA_CBS, TILE_SIZE_CBS
from rasterization.runner import Runner, _to_gaussian_data


class Rasterizer:
    """Same role as `runner.Rasterizer`: feed `splats` to the CBS rasterizer."""

    def __init__(self, cfg) -> None:
        if not has_cbs_support():
            raise RuntimeError(
                "CBS backend requires an A5 (arch35) build of gauss_splat: "
                "gauss_splat.has_cbs_support() is False.")
        self.cfg = cfg
        self._impl = RasterizerCBS()

    @staticmethod
    def _view_features(splats: dict, is_channel_first: bool):
        # cbs `features_sh` (Vi SH coefficients) is always created N-first [N, K, 3];
        # the channel-first path of `rasterize` skips the automatic N-first
        # conversion, so normalise it here.
        view_features = splats.get("features_sh", None)
        if view_features is not None and is_channel_first:
            view_features = view_features.permute(1, 2, 0).contiguous()
        return view_features

    def ascend_rasterize_splats(
        self,
        splats: dict,
        camera: CameraData,
        config: ConfigData
    ):
        gs = _to_gaussian_data(splats, self.cfg.is_channel_first)._replace(
            view_features=self._view_features(splats, self.cfg.is_channel_first),
            sigma=splats.get("sigma", None),
            weight_background=splats.get("weight_background", None),
        )
        colors, depths, _, info = self._impl.rasterize(gs, camera, config)
        # Same contract as the 3dgs wrapper: colors [B, H, W, 3], depths [B, H, W, 1].
        return colors, depths, None, info


class RunnerCBS(Runner):
    """3dgs `Runner` specialised for the CBS backend."""

    def _build_rasterizer(self):
        return Rasterizer(self.cfg)

    def _init_opacity(self) -> float:
        return INIT_OPA_CBS

    def _create_splats_kwargs(self) -> dict:
        return dict(
            lc_wsr_enable=self.cfg.lc_wsr_enable,
            learnable_background=self.cfg.learnable_background,
        )

    def _tile_size(self) -> int:
        return TILE_SIZE_CBS

    def _config_data(self, sh_degree: int, render_mode: str, bg_color=None) -> ConfigData:
        return ConfigData(
            sh_degree=sh_degree,
            tile_size=self._tile_size(),
            channel_first=self.cfg.is_channel_first,
            render_mode=render_mode,
            bg_color=bg_color,
            render_backend="cbs",
            if_depth_correct=self.cfg.if_depth_correct,
            use_weight_loss=self.cfg.use_weight_loss,
        )

    def _init_strategy(self):
        cfg = self.cfg
        self.strategy_name = "cbs_adc"
        strategy = CBSADCStrategy()
        strategy.set_channel_first(cfg.is_channel_first)
        if cfg.max_n_gaussian > 0:
            strategy.cap_max = cfg.max_n_gaussian
        strategy_state = strategy.initialize_state(
            0.01, torch.log, self.splats["means"].shape[self._n_dim], self.scene_scale, self.device
        )
        return strategy, strategy_state

    def _strategy_info(self, info):
        # CBSADCStrategy reads the N-first means2d gradient / radii directly.
        if info.get("means2d") is None or info["means2d"].grad is None:
            return None
        return dict(
            info,
            means2d=info["means2d"].grad.permute(0, 1, 3, 2)[0, 0],  # [N, 2]
            radii=info["radii"].permute(0, 1, 3, 2)[0, 0],           # [N, 2]
        )

    def _extra_loss(self, loss, depths, info, step, image_ids, camera_depth):
        # CBS Vi weight supervision (same schedule as the CBS reference pipeline):
        # depths of every training image are cached from step 9000, the loss terms
        # are included from step 10000 onwards.
        if not self.cfg.use_weight_loss:
            return loss
        device = self.device
        if step > 9000:
            if step < 10000:
                camera_depth[image_ids.item()] = depths.detach()
                depth_used = depths
            else:
                depth_used = camera_depth.get(image_ids.item(), depths)
            weight = info["weight"]
            norm_weight = weight / weight.mean().detach()
            depth2 = depth_used * depth_used * depth_used
            norm_depth = (depth2 / depth2.mean()).detach()
            supervise_mask = norm_depth < 0.5
            weight_loss = (
                F.l1_loss(norm_depth[supervise_mask] * 0, norm_weight[supervise_mask])
                if step > 10000 else torch.tensor(0.0, device=device)
            )
            weight_ratio = 0.1 * loss.detach()
            k_scale_weight = (weight_ratio / weight_loss.detach()).detach()
            loss = loss + (weight_loss * k_scale_weight if weight_loss > weight_ratio else weight_loss)
        return loss
