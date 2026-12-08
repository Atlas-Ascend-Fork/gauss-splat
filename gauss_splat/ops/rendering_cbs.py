# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cube-based-splatting (CBS) rasterizer, built on the 3dgs ``Rasterizer`` skeleton.

The public API (``rasterize(gs, camera, config)`` / ``rasterization(...)``), the
data types and ``RastCtx`` are shared with :mod:`gauss_splat.ops.rendering`; only
the internal pipeline differs:

    sh_preprocess -> spherical_harmonics (colors, plus the view-importance Vi)
    -> projection_three_dims_gaussian_fused (culling, RastCtx buffers)
    -> color_exposure -> cube_based_splatting (tile_size 16)

CBS is A5/arch35 only and renders a single camera per call.
"""

from typing import Optional, Tuple

import torch
from torch import Tensor

import acl

import gauss_splat.gsplat_c as _C

from .rendering import (
    CameraData,
    ConfigData,
    GaussianData,
    Rasterizer,
    _inv4x4,
    _resolve_bg_color,
    _validate_inputs,
    assert_check,
)
from .rast_ctx import RastCtx, OutputConfig
from .spherical_harmonics import spherical_harmonics
from .sh_preprocess import sh_preprocess
from .projection_three_dims_gaussian_fused import projection_three_dims_gaussian_fused
from .color_exposure import color_exposure
from .cube_based_splatting import cube_based_splatting


class RasterizerCBS(Rasterizer):
    """CBS rasterizer: same public interface as the 3dgs ``Rasterizer``."""

    def __init__(self) -> None:
        super().__init__()
        if not getattr(_C, "has_cbs", False):
            raise RuntimeError(
                "CBS backend requires an A5 (arch35) build of gauss_splat: "
                "gauss_splat.has_cbs_support() is False.")

    def rasterize(
        self,
        gs: GaussianData,
        camera: CameraData,
        config: ConfigData = ConfigData()
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], dict]:
        assert_check(camera.w2c.shape[0] == 1,
                     f"CBS backend supports a single camera per call, got C={camera.w2c.shape[0]}.")
        return super().rasterize(gs, camera, config)

    def rasterization(
        self,
        cam: Tuple,
        size: Tuple,
        tile_size: int,
        active_sh_degree: int,
        splats: dict,
        camera_model: str = "pinhole",
        if_depth_correct: bool = False,
        use_weight_loss: bool = False,
    ) -> Tuple[Tensor, Tensor, dict]:
        """Convenience wrapper over a ``splats`` dict (same contract as the 3dgs one,
        plus the CBS keys ``features_sh`` (Vi coefficients), ``sigma`` and
        ``weight_background``)."""
        is_channel_first = splats.get("is_channel_first", False)
        colors = splats["sh"]
        if is_channel_first:
            features_dc = colors[:1].contiguous()           # [1, 3, N]
            features_sh = colors[1:].contiguous()           # [K-1, 3, N]
        else:
            features_dc = colors[:, :1, :].contiguous()     # [N, 1, 3]
            features_sh = colors[:, 1:, :].contiguous()     # [N, K-1, 3]
        # The CBS training utils create `features_sh` as N-first [N, K, 3] whatever the
        # splats layout; the channel-first path skips the automatic N-first conversion,
        # so normalise it here.
        view_features = splats.get("features_sh", None)
        if view_features is not None and is_channel_first:
            view_features = view_features.permute(1, 2, 0).contiguous()
        gs = GaussianData(
            means=splats["means"],
            quats=splats["quats"],
            scales=splats["scales"],
            opacities=splats["opacities"],
            features_dc=features_dc,
            features_sh=features_sh,
            view_features=view_features,
            sigma=splats.get("sigma", None),
            weight_background=splats.get("weight_background", None),
        )

        camtoworlds, ks, render_mode = cam
        camera = CameraData(
            width=size[0],
            height=size[1],
            w2c=_inv4x4(camtoworlds),
            ks=ks,
            camera_model=camera_model
        )
        config = ConfigData(
            sh_degree=active_sh_degree,
            tile_size=tile_size,
            render_mode=render_mode,
            scale_log=True,
            opacity_logit=True,
            channel_first=is_channel_first,
            bg_color=_resolve_bg_color(splats),
            render_backend="cbs",
            if_depth_correct=if_depth_correct,
            use_weight_loss=use_weight_loss
        )

        render_colors, render_depths, _, info = self.rasterize(gs, camera, config)
        return render_colors, render_depths, info

    def _cbs_tile2image(self, rendered_image, B, C, height, width):
        """[B,C,nh,nw,ch,ts,ts] tile output -> [B,C,H,W,ch], cropped to the image."""
        ts = self.tile_size
        nh = self.tilenum_height
        nw = self.tilenum_width
        image = rendered_image.reshape(B, C, nh, nw, -1, ts, ts).permute(0, 1, 2, 5, 3, 6, 4)
        image = image.reshape(B, C, nh * ts, nw * ts, -1)
        return image[:, :, :height, :width, :]

    def _rasterization(
        self,
        gs: GaussianData,
        camera: CameraData,
        config: ConfigData,
        rast_ctx: Optional[RastCtx] = None
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], dict]:
        # Internal pipeline is channel-first only; `rasterize` normalises input.
        means, quats, scales, opacities = gs.means, gs.quats, gs.scales, gs.opacities
        scales = torch.exp(scales) if config.scale_log else scales
        opacities = torch.sigmoid(opacities) if config.opacity_logit else opacities
        shs = torch.cat([gs.features_dc, gs.features_sh], dim=0).contiguous()
        width, height, viewmats, ks, camera_model = (camera.width, camera.height, camera.w2c,
            camera.ks, camera.camera_model)
        sh_degree, render_mode = config.sh_degree, config.render_mode

        num_gs = means.shape[-1]
        C = viewmats.shape[0]
        B = 1
        valid_gs = (means, quats, scales, opacities, shs)
        valid_cam = (viewmats, ks, camera_model, render_mode)
        _validate_inputs(valid_gs, valid_cam, sh_degree, num_gs, C)

        camtoworlds = _inv4x4(viewmats)
        rays_d = sh_preprocess(camtoworlds, means)   # [B, 3, N] unit dirs
        k = (sh_degree + 1) ** 2
        colors = spherical_harmonics(
            sh_degree,
            rays_d.reshape(B, 3, num_gs),
            shs[:k].reshape(B, k, 3, num_gs),
        )
        colors = (colors + 0.5).clip(min=0.0)

        rast_ctx = self.rast_ctx if rast_ctx is None else rast_ctx
        rast_ctx.features.backend = "cbs"
        rast_ctx.features.if_depth_correct = config.if_depth_correct
        # alpha_max / grad_abs are produced by the projection backward and consumed
        # by cube_based_splatting, so they are always enabled on this backend.
        output_config = OutputConfig(alpha_max_enable=True, grad_abs_enable=True)
        rast_ctx.prealloc_if_need(B, C, num_gs, means.device, output_config)

        vi = torch.ones(B, C, num_gs, dtype=torch.float32, device=means.device)
        if gs.view_features is not None:
            # View-importance Vi: SH over channel 0 of the CBS `features_sh`
            # coefficients (same semantics as the CBS reference
            # `camera_sh[:, :k, 0:1]`); the SH degree follows the colors.
            assert_check(gs.view_features.shape[0] >= k,
                         f"Invalid shape for view_features: {tuple(gs.view_features.shape)}; expected [K>={k},3,N]")
            vi_coeffs = gs.view_features[:k, 0:1, :].contiguous().unsqueeze(0)   # [B, k, 1, N]
            vi = spherical_harmonics(sh_degree, rays_d.reshape(B, 3, num_gs), vi_coeffs)
            vi = vi.expand(B, C, num_gs).contiguous()                # [B, C, N]
        sigma = (gs.sigma if gs.sigma is not None
                 else torch.tensor([1.0], dtype=torch.float32, device=means.device))

        means2d, depths, conics, opacities, radius, covars2d, colors, cnt, proj_filter, vi_culling = projection_three_dims_gaussian_fused(
            means.reshape(B, 3, num_gs),
            colors,
            None,
            quats.reshape(B, 4, num_gs),
            scales.reshape(B, 3, num_gs),
            opacities.reshape(B, num_gs),
            viewmats.reshape(B, C, 4, 4).contiguous(),
            ks.reshape(B, C, 3, 3),
            vi, sigma,
            rast_ctx,
            width,
            height
        )

        # apply color exposure (same as the 3dgs pipeline)
        color_exposure_enable = rast_ctx.features.color_exposure_enable
        if color_exposure_enable and camera.exposure is not None:
            exposure = camera.exposure
            if exposure.shape[-2:] == (4, 3):
                exposure = exposure.transpose(-2, -1)
            if exposure.shape[-2:] == (3, 4):
                exposure = exposure.reshape(*exposure.shape[:-2], -1)
            exposure = exposure.contiguous()
            colors = color_exposure(colors, means2d, exposure, cnt, width, height, config.clamp_color_min)

        return self._cbs_render(gs, camera, config, rast_ctx, means2d, depths, conics, opacities,
                                radius, covars2d, colors, cnt, proj_filter, vi_culling)

    def _cbs_render(
        self,
        gs: GaussianData,
        camera: CameraData,
        config: ConfigData,
        rast_ctx: RastCtx,
        means2d, depths, conics, opacities, radius, covars2d, colors, cnt, proj_filter, vi_culling
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], dict]:
        width, height = camera.width, camera.height
        B, C = cnt.shape[0], cnt.shape[1]
        num_gs = means2d.shape[-1]
        device = means2d.device

        # The render stage takes inverse depth (1/z). Culled Gaussians (depth 0 or
        # uninitialised beyond cnt) are never rendered; the clamp keeps their inverse
        # finite so a zero gradient from the render backward cannot turn into NaN
        # (same guard as the 3dgs pipeline).
        inv_depths = 1.0 / depths.clamp(min=1e-6)
        bg_color = (config.bg_color if config.bg_color is not None
                    else torch.zeros(3, dtype=torch.float32, device=device))
        weight_background = (gs.weight_background if gs.weight_background is not None
                             else torch.tensor([0.1], dtype=torch.float32, device=device))

        block_dim = acl.get_device_capability(0, 1)[0]
        workspaces = rast_ctx.cbs_outputs_for(
            B, C, num_gs, self.tile_grid.shape[0], block_dim, device, color_dim=colors.shape[2])

        # Culling / backward flags follow the CBS reference pipeline: polynomial
        # culling with the fixed threshold (use_tightest_culling=False) and the
        # approximate backward (use_approximate_bwd=True).
        render_result, weight = cube_based_splatting(
            means2d,
            opacities.unsqueeze(2),
            vi_culling.unsqueeze(2),
            conics,
            covars2d,
            cnt,
            self.tile_grid.float(),
            colors,
            inv_depths,
            bg_color,
            weight_background,
            width,
            height,
            self.tile_size,
            config.use_weight_loss,
            workspaces["lb_sched"],
            workspaces["lb_sched_bwd"],
            False,
            True,
            False,
            workspaces["gather_result"],
            workspaces["tiles_per_gauss"],
            workspaces["gather_valid_gauss"],
            workspaces["tiles_per_gauss_cumsum"],
            workspaces["tile_gs_num"],
            workspaces["tile_gs_start_pos"],
            None,
            workspaces["d_gs"],
            rast_ctx.alpha_max,
            rast_ctx.grad_abs,
            True
        )

        render = self._cbs_tile2image(render_result, B, C, height, width)[0]   # [B, H, W, 4]
        weight_image = self._cbs_tile2image(weight, B, C, height, width)[0]
        render_colors = render[..., :3]
        render_depths = render[..., 3:4]

        compact_count = int(cnt[0, 0].item())
        gaussian_ids = rast_ctx.filter_outputs["dense_indices"][0, 0, :compact_count].long()

        meta = {
            "gaussian_ids": gaussian_ids,
            "means2d": means2d,
            "radii": radius,
            "depths": inv_depths,
            "conics": conics,
            "opacities": opacities,
            "width": width,
            "height": height,
            "n_cameras": C,
            "proj_filter": proj_filter,
            "n_gaussians": num_gs,
            "alpha_max": rast_ctx.alpha_max,
            "grad_abs": rast_ctx.grad_abs,
            "weight": weight_image,
        }
        return render_colors, render_depths, None, meta
