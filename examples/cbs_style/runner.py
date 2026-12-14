# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CBS training front-end: the 3dgs `Runner` with the CBS backend hooks.

Rendering needs no override here: `rasterization.runner.Rasterizer` feeds the
unified `gauss_splat.Rasterizer`, which dispatches to the CBS pipeline via
`ConfigData.render_backend` (filled from the config / `--render-backend`).
"""

import torch
import torch.nn.functional as F

from rasterization.runner import Runner


class CBSRunner(Runner):
    """3dgs `Runner` specialised for the CBS backend.

    Tile size and initial opacity come from `CBSConfig` defaults, so only the
    CBS-only hooks are overridden: the splats extras (Vi coefficients, sigma,
    learnable background weight), the CBS densification strategy, and the Vi
    weight supervision loss.
    """

    def _create_splats_kwargs(self) -> dict:
        return dict(
            lc_wsr_enable=self.cfg.lc_wsr_enable,
            learnable_background=self.cfg.learnable_background,
        )

    def _init_strategy(self):
        cfg = self.cfg
        strategy = cfg.strategy
        strategy.set_channel_first(cfg.is_channel_first)
        # CBS keeps the densification state on the strategy itself, so the
        # runner's strategy_state stays None.
        strategy.initialize_state(
            0.01, torch.log, self.splats["means"].shape[self._n_dim], self.scene_scale, self.device
        )
        return strategy, None

    def _strategy_info(self, info):
        # CBSADCStrategy reads the means2d gradient / radii directly ([N, 2]).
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
