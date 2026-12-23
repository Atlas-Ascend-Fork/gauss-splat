# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import math
import os
from typing import Dict, Optional, Tuple, NamedTuple

import torch
from torch import Tensor

import acl

import gauss_splat.gsplat_c as _C

from .spherical_harmonics import spherical_harmonics
from .sh_preprocess import sh_preprocess
from .projection_three_dims_gaussian_fused import projection_three_dims_gaussian_fused
from .color_exposure import color_exposure
from .flash_gaussian_build_mask import flash_gaussian_build_mask
from .gaussian_sort import gaussian_sort
from .calc_render import calc_render
from .get_render_schedule import get_render_schedule_cpp
from .cube_based_splatting import cube_based_splatting
from .rast_ctx import RastCtx
from .rast_ctx import OutputConfig


class GaussianData(NamedTuple):
    means: Tensor                        # 高斯球三维坐标
    quats: Tensor                        # 高斯球旋转四参数
    scales: Tensor                       # 高斯球缩放参数
    opacities: Tensor                    # 高斯球透明度
    features_dc: Optional[Tensor]        # 高斯球球谐DC系数
    features_sh: Optional[Tensor]        # 高斯球球谐SH高阶系数
    # CBS (cube-based splatting) extras, ignored by the 3dgs pipeline. The Vi SH
    # coefficients follow the customer-pipeline split into the degree-0 term
    # (`features_do`) and the higher orders (`features_ro`); layout follows the
    # other fields: N-first [N,1,3] / [N,K-1,3] when channel_first=False,
    # channel-first [1,3,N] / [K-1,3,N] otherwise. sigma and weight_background
    # are [1] scalars.
    features_do: Optional[Tensor] = None       # CBS 视角相关 Vi 的球谐DC（0阶）系数（cbs splats["features_do"]）
    features_ro: Optional[Tensor] = None       # CBS 视角相关 Vi 的球谐高阶系数（cbs splats["features_ro"]）
    sigma: Optional[Tensor] = None              # CBS 深度修正 σ（lc_wsr），None 时取 1.0
    weight_background: Optional[Tensor] = None  # CBS 可学习背景权重，None 时取 0.1


class CameraData(NamedTuple):
    width: int                           # 渲染图像宽度
    height: int                          # 渲染图像高度
    w2c: Tensor                          # 相机外参
    ks: Tensor                           # 相机内参
    camera_model: str = "pinhole"        # 相机模型，支持：pinhole / ortho / fisheye
    exposure: Optional[Tensor] = None    # 曝光矩阵，支持：全局模式, 格网模式


class ConfigData(NamedTuple):
    sh_degree: int = 3                   # 球谐系数
    tile_size: int = 32                  # 分块大小
    render_mode: str = "RGB"             # 渲染模式，支持：RGB，RGB+D
    scale_log: bool = True               # scale数据域，True: scale数据处于log域，内部将取exp操作
    opacity_logit: bool = True           # opacity数据域，True: opacity数据处于logit域，内部将取sigmoid操作
    channel_first: bool = False          # 数据布局方式, True：通道数据为第一维
    clamp_color_min: bool = True         # 颜色曝光时是否做clamp到0的处理
    bg_color: Optional[Tensor] = None    # 背景色
    alpha_max_enable: bool = False       # 是否计算Per-Gaussian 最大α_T
    grad_abs_enable: bool = False        # 是否计算绝对值梯度
    bbox_mult: float = 1.0               # FastGS紧凑盒乘数：内核级tile覆盖盒收缩（1.0=原行为），误用仅优雅降质
    camera_grad_enable: bool = False     # 是否计算相机位姿（内外参）梯度
    # Backend switch: "3dgs" (A2/A3/A5) or "cbs" (cube-based splatting, A5 only).
    # `Rasterizer.rasterize` dispatches to the matching internal pipeline.
    render_backend: str = "3dgs"
    if_depth_correct: bool = False           # cbs：vi_culling = vi * max(0, 1 - depth/sigma)
    use_weight_loss: bool = False            # cbs：渲染时输出 weight 供 weight loss 使用


class ConfigExtra(NamedTuple):
    """Opt-in render extras beyond the standard ConfigData contract.

    tile_sample_ratio: keep only ~ratio of the tiles per render call
    (1.0 = full render, the default). Unlike bbox_mult, sampling leaves
    SKIPPED tiles' pixels undefined — the caller MUST compensate (GT-fill
    + loss rescale, see FastGSRunner) or the training loss is corrupted.
    It lives in this separate struct so that a plain ConfigData call can
    never silently enable partial rendering.
    """
    tile_sample_ratio: float = 1.0


def assert_check(condition, message):
    if not condition:
        raise ValueError(message)


def _inv4x4(mat):
    if mat.shape[-2:] == (4, 4) and os.environ.get("GS_INV4X4_PYTHON", "0") != "1":
        import numpy as np
        mat_cpu = mat.detach().cpu().numpy()
        inv = torch.from_numpy(np.linalg.inv(mat_cpu.copy()))
        return inv.to(mat.device, mat.dtype)
    return torch.linalg.inv(mat)


def _validate_inputs(
    gs: Tuple,
    camera: Tuple,
    sh_degree: int,
    N: int,
    C: int
) -> None:
    means, quats, scales, opacities, shs = gs
    viewmats, ks, camera_model, render_mode = camera
    # Pure channel-first op: [D,N] / [K,3,N].
    assert_check(means.shape == (3, N), f"Invalid shape for means: {means.shape}; expected [3,N]")
    assert_check(quats.shape == (4, N), f"Invalid shape for quats: {quats.shape}; expected [4,N]")
    assert_check(scales.shape == (3, N), f"Invalid shape for scales: {scales.shape}; expected [3,N]")
    assert_check(opacities.shape == (N,), f"Invalid shape for opacities: {opacities.shape}")
    assert_check(viewmats.shape == (C, 4, 4), f"Invalid shape for viewmats: {viewmats.shape}")
    assert_check(ks.shape == (C, 3, 3), f"Invalid shape for ks: {ks.shape}")
    assert_check(camera_model in ["pinhole", "ortho", "fisheye"], f"Invalid camera_model: {camera_model}")
    assert_check(render_mode in ["RGB", "D", "ED", "RGB+D", "RGB+ED"], f"Invalid render_mode: {render_mode}")

    assert_check((shs.dim() == 3 and shs.shape[1] == 3 and shs.shape[2] == N), f"Invalid shape for shs: {shs.shape}; expected [K,3,N]")

    max_coeffs = (sh_degree + 1) ** 2
    num_coeffs = shs.shape[0]
    assert_check(max_coeffs <= num_coeffs, f"Invalid sh_degree for shs shape: {shs.shape}")


def _resolve_bg_color(splats: dict) -> Optional[Tensor]:
    """从 splats 字典解析可选背景色；None 表示关闭。"""
    device = splats["means"].device
    raw = splats.get("bg_color", None)
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        # 不 detach：允许 bg_color 为 nn.Parameter，由 CalcRender.backward 返回 v_bg。
        bg_color = raw.to(dtype=torch.float32, device=device).reshape(-1)
    else:
        bg_color = torch.as_tensor(raw, dtype=torch.float32, device=device).reshape(-1)
    if bg_color.numel() != 3:
        raise ValueError(
            f"splats['bg_color'] must have 3 elements, got {tuple(bg_color.shape)}")
    return bg_color.contiguous()


class Rasterizer:
    def __init__(self) -> None:
        self.tile_size = 32
        self.pix_coord = None
        self.padded_width = None
        self.padded_height = None
        self.tile_grid = None
        self.tilenum_height = None
        self.tilenum_width = None
        self._geometry_key = None
        self.rast_ctx = RastCtx()
        # Tile-overlap sampling rotation cursor (persists across render calls)
        self._sample_off = 0

    @staticmethod
    def _gs_to_channel_first(gs: GaussianData) -> GaussianData:
        """Convert GaussianData from N-first to the internal channel-first layout.

        N-first:       means/quats/scales [N,D], sh [N,K,3],
                       features_do [N,1,3], features_ro [N,K-1,3]
        channel-first: means/quats/scales [D,N], sh [K,3,N],
                       features_do [1,3,N], features_ro [K-1,3,N]
        opacities are layout independent ([N] in both modes).
        """
        features_dc = gs.features_dc
        features_sh = gs.features_sh
        features_do = gs.features_do
        features_ro = gs.features_ro
        if features_dc is not None and features_dc.dim() == 3:
            features_dc = features_dc.permute(1, 2, 0).contiguous()
        if features_sh is not None and features_sh.dim() == 3:
            features_sh = features_sh.permute(1, 2, 0).contiguous()
        if features_do is not None and features_do.dim() == 3:
            features_do = features_do.permute(1, 2, 0).contiguous()
        if features_ro is not None and features_ro.dim() == 3:
            features_ro = features_ro.permute(1, 2, 0).contiguous()
        return GaussianData(
            means=gs.means.transpose(0, 1).contiguous(),
            quats=gs.quats.transpose(0, 1).contiguous(),
            scales=gs.scales.transpose(0, 1).contiguous(),
            opacities=gs.opacities,
            features_dc=features_dc,
            features_sh=features_sh,
            features_do=features_do,
            features_ro=features_ro,
            sigma=gs.sigma,
            weight_background=gs.weight_background,
        )

    def tile2image(self, rendered_image, height, width):
        ts = self.tile_size
        nh = self.tilenum_height
        nw = self.tilenum_width
        rendered_image = rendered_image.reshape(nh, nw, ts, ts, -1).transpose(1, 2).reshape(nh * ts, nw * ts, -1)
        return rendered_image.permute(2, 0, 1)[:, :height, :width]

    def get_render_input(self, gs, depths, _cam_view):
        means2d, colors, opacities, conics = gs
        cf_means2 = means2d[0, _cam_view]
        cf_colors3 = colors[0, _cam_view]
        cf_opacity = opacities[0, _cam_view]

        inv_x_0 = conics[0, _cam_view, 0, :]
        inv_x_1 = conics[0, _cam_view, 1, :]
        inv_x_2 = conics[0, _cam_view, 2, :]

        cf_depths = depths[0, _cam_view].unsqueeze(0)
        ts = self.tile_size
        height = self.padded_height
        width = self.padded_width
        pix_coords = self.pix_coord.reshape(height // ts, ts, width // ts, ts, 2) \
            .permute(0, 2, 1, 3, 4).reshape(height // ts * width // ts, ts * ts, 2) \
            .permute(0, 2, 1).to(torch.float32).contiguous()
        cf_gs = cf_means2, cf_colors3, cf_opacity, inv_x_0, inv_x_1, inv_x_2, cf_depths
        return (cf_gs, pix_coords)

    def rasterize(
        self,
        gs: GaussianData,
        camera: CameraData,
        config: ConfigData = ConfigData(),
        config_extra: ConfigExtra = ConfigExtra()
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], Dict]:
        # Normalise N-first input once at the public enhance-API boundary.
        # ConfigData is an immutable NamedTuple; _replace returns a new instance,
        # so the caller's config is unchanged and every call converts independently.
        if not config.channel_first:
            gs = self._gs_to_channel_first(gs)
            config = config._replace(channel_first=True)

        width, height = camera.width, camera.height
        device = gs.means.device
        tile_size = config.tile_size
        geometry_key = (math.ceil(width / tile_size) * tile_size,
                        math.ceil(height / tile_size) * tile_size,
                        tile_size, device)
        if self.tile_grid is None or self._geometry_key != geometry_key:
            self.tile_size = tile_size
            self.tilenum_height = math.ceil(height / tile_size)
            self.tilenum_width = math.ceil(width / tile_size)
            self.padded_height = self.tilenum_height * tile_size
            self.padded_width = self.tilenum_width * tile_size
            self.tile_grid = torch.stack(torch.meshgrid(torch.arange(0, self.padded_height, tile_size),
                torch.arange(0, self.padded_width, tile_size), indexing='ij'), dim=-1).view(-1, 2).to(device)
            self.pix_coord = torch.stack(torch.meshgrid(torch.arange(self.padded_width),
                torch.arange(self.padded_height), indexing='xy'), dim=-1).to(device)
            self._geometry_key = geometry_key

        # --render-backend selects the internal pipeline; the public contract
        # (inputs, layout normalisation, return tuple) is shared by both.
        if config.render_backend == "cbs":
            if not getattr(_C, "has_cbs", False):
                raise RuntimeError(
                    "CBS backend requires an A5 (arch35) build of gauss_splat: "
                    "gauss_splat.has_cbs_support() is False.")
            assert_check(camera.w2c.shape[0] == 1,
                         f"CBS backend supports a single camera per call, got C={camera.w2c.shape[0]}.")
            # CBS renders every tile: reject tile sampling instead of silently
            # ignoring it (the caller's loss compensation would be wrong).
            assert_check(config_extra.tile_sample_ratio >= 1.0,
                         "CBS backend does not support tile sampling "
                         "(ConfigExtra.tile_sample_ratio must be >= 1.0).")
            return self._rasterization_cbs(gs, camera, config)
        return self._rasterization_3dgs(gs, camera, config, config_extra=config_extra)

    def rasterization(
        self,
        cam: Tuple,
        size: Tuple,
        tile_size: int,
        active_sh_degree: int,
        splats: dict,
        camera_model: str = "pinhole",
        render_backend: str = "3dgs",
        if_depth_correct: bool = False,
        use_weight_loss: bool = False,
    ) -> Tuple[Tensor, Tensor, Dict]:
        """Convenience wrapper over a ``splats`` dict.

        Same contract for both backends; the CBS-only keys ``features_do`` /
        ``features_ro`` (Vi SH coefficients), ``sigma`` and ``weight_background``
        are picked up from ``splats`` when present and ignored by the 3dgs
        pipeline.
        """
        ### wrapper gaussian-relatived data
        # No layout conversion here: pass the flag to `rasterize`, which owns the
        # N-first -> channel-first conversion. dc/sh are split by input layout.
        is_channel_first = splats.get("is_channel_first", False)
        colors = splats["sh"]
        if is_channel_first:
            features_dc = colors[:1].contiguous()           # [1, 3, N]
            features_sh = colors[1:].contiguous()           # [K-1, 3, N]
        else:
            features_dc = colors[:, :1, :].contiguous()     # [N, 1, 3]
            features_sh = colors[:, 1:, :].contiguous()     # [N, K-1, 3]
        # The CBS training utils create `features_do` / `features_ro` as N-first
        # [N, 1, 3] / [N, K-1, 3] whatever the splats layout; the channel-first
        # path skips the automatic N-first conversion, so normalise them here.
        features_do = splats.get("features_do", None)
        features_ro = splats.get("features_ro", None)
        if is_channel_first:
            if features_do is not None:
                features_do = features_do.permute(1, 2, 0).contiguous()
            if features_ro is not None:
                features_ro = features_ro.permute(1, 2, 0).contiguous()
        gs = GaussianData(
            means=splats["means"],                          # [3, N] or [N, 3]
            quats=splats["quats"],                          # [4, N] or [N, 4]
            scales=splats["scales"],                        # [3, N] or [N, 3]
            opacities=splats["opacities"],                  # [N]
            features_dc=features_dc,
            features_sh=features_sh,
            features_do=features_do,
            features_ro=features_ro,
            sigma=splats.get("sigma", None),
            weight_background=splats.get("weight_background", None),
        )

        ### wrapper camera-relatived data
        camtoworlds, ks, render_mode = cam
        w2c = _inv4x4(camtoworlds)
        camera = CameraData(
            width=size[0],
            height=size[1],
            w2c=w2c,
            ks=ks,
            camera_model=camera_model
        )

        ### wrapper config-relatived data
        config = ConfigData(
            sh_degree=active_sh_degree,
            tile_size=tile_size,
            render_mode=render_mode,
            scale_log=True,
            opacity_logit=True,
            channel_first=is_channel_first,
            bg_color=_resolve_bg_color(splats),
            alpha_max_enable=splats.get("alpha_max_enable", False),
            grad_abs_enable=splats.get("grad_abs_enable", False),
            camera_grad_enable=splats.get("camera_grad_enable", False),
            render_backend=render_backend,
            if_depth_correct=if_depth_correct,
            use_weight_loss=use_weight_loss,
        )

        ### invoke enhance api
        render_colors, render_depth, render_alphas, info =\
            self.rasterize(gs, camera, config)
        return render_colors, render_depth, info

    def _rasterization_3dgs(
        self,
        gs: GaussianData,
        camera: CameraData,
        config: ConfigData,
        rast_ctx: Optional[RastCtx] = None,
        config_extra: ConfigExtra = ConfigExtra()
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], Dict]:
        # Internal pipeline is channel-first only; `rasterize` normalises input.
        means, quats, scales, opacities = gs.means, gs.quats, gs.scales, gs.opacities
        scales = torch.exp(scales) if config.scale_log else scales
        opacities = torch.sigmoid(opacities) if config.opacity_logit else opacities
        shs = torch.cat([gs.features_dc, gs.features_sh], dim=0).contiguous()
        width, height, viewmats, ks, camera_model = (camera.width, camera.height, camera.w2c,
            camera.ks, camera.camera_model)
        sh_degree, tile_size, render_mode, bg_color = (config.sh_degree, config.tile_size,
            config.render_mode, config.bg_color)
        bbox_mult = config.bbox_mult                    # kernel-side compact-box factor
        tile_sample_ratio = config_extra.tile_sample_ratio  # python-side tile sampling

        num_gs = means.shape[-1]
        C = viewmats.shape[0]
        B = 1
        valid_gs = (means, quats, scales, opacities, shs)
        valid_cam = (viewmats, ks, camera_model, render_mode)
        _validate_inputs(valid_gs, valid_cam, sh_degree, num_gs, C)

        if C > 1:
            rendered = []
            depths_per_view = []
            alphas_per_view = []
            infos = []
            for camera_index in range(C):
                # Each view needs its projection buffers until its backward pass.
                gs_per_view = gs
                cam_per_view = camera._replace(
                    w2c=viewmats[camera_index:camera_index + 1],
                    ks=ks[camera_index:camera_index + 1],
                )

                image, depth, alpha, info = self._rasterization_3dgs(
                    gs_per_view, cam_per_view, config, RastCtx(), config_extra=config_extra
                )
                rendered.append(image)
                depths_per_view.append(depth)
                alphas_per_view.append(alpha)
                infos.append(info)
            meta = infos[0].copy()
            # Keep graph-connected tensors and per-view compacted Gaussian mappings.
            # The concatenated means2d below is metadata, not an ancestor of the loss.
            meta["view_infos"] = infos
            for key in ("means2d", "radii", "proj_filter"):
                meta[key] = torch.cat([info[key] for info in infos], dim=1)
            meta["alpha_max"] = None
            meta["grad_abs"] = None
            meta["gaussian_ids"] = None
            meta["n_cameras"] = C
            alphas = (torch.cat(alphas_per_view, dim=0)
                      if all(alpha is not None for alpha in alphas_per_view) else None)
            return (torch.cat(rendered, dim=0), torch.cat(depths_per_view, dim=0),
                alphas, meta)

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
        output_config = OutputConfig(
            alpha_max_enable=config.alpha_max_enable,
            grad_abs_enable=config.grad_abs_enable,
            camera_grad_enable=config.camera_grad_enable,
        )
        rast_ctx.prealloc_if_need(B, C, num_gs, means.device, output_config)
        vi = torch.ones(B, C, num_gs, dtype=torch.float32, device=means.device)
        sigma = torch.tensor([1.0], dtype=torch.float32, device=means.device)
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

        # apply color exposure
        color_exposure_enable = (rast_ctx is not None and rast_ctx.features.color_exposure_enable)
        if color_exposure_enable and camera.exposure is not None:
            exposure = camera.exposure
            if exposure.shape[-2:] == (4, 3):
                exposure = exposure.transpose(-2, -1)
            if exposure.shape[-2:] == (3, 4):
                exposure = exposure.reshape(*exposure.shape[:-2], -1)
            exposure = exposure.contiguous()
            colors = color_exposure(colors, means2d, exposure, cnt, width, height, config.clamp_color_min)

        # Baseline (migration source) fed inverse depth (1/z) to the render stage,
        # while this projection op already returns camera-space z. Restore the
        # baseline rendered-depth metric by inverting here. The tile sort key
        # below keeps the direct depth z so the ascending gaussian_sort still
        # yields the same nearest-first compositing order. Clamp guards culled
        # (depth==0) entries against inf; they are never rendered.
        inv_depths = 1.0 / depths.clamp(min=1e-6)

        with torch.no_grad():
            tile_sums, tile_offsets, tile_depths, tile_gauss_ids = (
                flash_gaussian_build_mask(
                    means2d,
                    opacities.unsqueeze(2),
                    conics,
                    covars2d,
                    depths.unsqueeze(2),
                    cnt.unsqueeze(2),
                    self.tile_grid.float(),
                    width,
                    height,
                    tile_size,
                    bbox_mult
                )
            )
            # tile_sums_3d represent the number of overlapped gaussian splats per tile
            tile_sums_3d = tile_sums.squeeze(-1)
            tile_sums_3d, _sample_mask_2d, _ratio_eff = self._sample_tiles(
                tile_sums_3d, tile_sample_ratio
            )
            if _sample_mask_2d is not None:
                sorted_cnts = tile_sums_3d.sum(dim=-1)
            else:
                sorted_cnts = tile_offsets.squeeze(-1)[:, :, -1]
            sorted_cnts_flatten = sorted_cnts.flatten()
            sorted_offset = torch.cumsum(sorted_cnts_flatten, dim=0)
            tile_sums_cpu = tile_sums_3d.cpu().to(torch.int64)

            vector_num = acl.get_device_capability(0, 1)[0]
            max_tile_gauss = torch.amax(tile_sums).item()
            lb_sched_tensor = get_render_schedule_cpp(tile_sums_cpu, vector_num).npu()

            sorted_gs_ids = gaussian_sort(
                lb_sched_tensor,
                tile_sums_3d.to(torch.int32),
                tile_depths,
                tile_gauss_ids,
                sorted_offset,
                max_tile_gauss,
            )

        render_colors = []
        render_depths = []
        render_alphas = []
        for _batch_id in range(0, B):
            for _cam_view in range(0, C):
                gs_tuple = means2d, colors, opacities, conics
                cf_gs, pix_coords = self.get_render_input(gs_tuple, inv_depths, _cam_view)
                (
                    cf_means2,
                    cf_colors3,
                    cf_opacity,
                    inv_x_0,
                    inv_x_1,
                    inv_x_2,
                    cf_depths,
                ) = cf_gs
                view_idx = _batch_id * C + _cam_view
                start_index = sorted_offset[view_idx - 1] if view_idx > 0 else 0
                end_index = sorted_offset[view_idx]
                sorted_gs_id = sorted_gs_ids[start_index:end_index]
                lb_sched = lb_sched_tensor[_batch_id, _cam_view, :]

                cf_render_colors, cf_render_depths, cf_render_alpha = calc_render(
                    cf_means2,
                    inv_x_0,
                    inv_x_1,
                    inv_x_2,
                    cf_opacity,
                    cf_colors3,
                    cf_depths,
                    pix_coords,
                    lb_sched,
                    sorted_gs_id,
                    bg_color,
                    rast_ctx,
                )
                cf_render_colors = self.tile2image(
                    cf_render_colors.permute(1, 2, 0), height, width
                )
                # simt backend returns depth as [T, P]
                if cf_render_depths.dim() == 2:
                    cf_render_depths = cf_render_depths.unsqueeze(-1)
                cf_render_depths = self.tile2image(
                    cf_render_depths.permute(1, 2, 0), height, width
                )
                # alpha [T, P] -> [1, T, P] -> tile2image [1, H, W] -> [H, W, 1]
                # clip_gsids (A2/A3) 没有 alpha 输出，此时保持 None。
                if cf_render_alpha is not None:
                    cf_render_alpha = cf_render_alpha.unsqueeze(-1).permute(2, 0, 1)
                    cf_render_alpha = self.tile2image(cf_render_alpha, height, width)
                    cf_render_alpha = cf_render_alpha.permute(1, 2, 0)

                render_colors.append(cf_render_colors.permute(1, 2, 0))
                render_depths.append(cf_render_depths.permute(1, 2, 0))
                render_alphas.append(cf_render_alpha)
        render_colors = torch.stack(render_colors)
        render_depths = torch.stack(render_depths)
        if all(a is not None for a in render_alphas):
            render_alphas = torch.stack(render_alphas).clamp(0.0, 1.0)
        else:
            render_alphas = None

        gaussian_ids = None
        if C == 1 and rast_ctx.features.use_arch35:
            compact_count = int(cnt[0, 0].item())
            gaussian_ids = rast_ctx.filter_outputs["dense_indices"][0, 0, :compact_count].long()

        meta = {
            "gaussian_ids": gaussian_ids,
            "means2d": means2d,
            "radii": radius,
            "width": width,
            "height": height,
            "n_cameras": C,
            "proj_filter": proj_filter,
            "n_gaussians": num_gs,
            "alpha_max": rast_ctx.alpha_max,
            "grad_abs": rast_ctx.grad_abs,
        }
        if _sample_mask_2d is not None:
            _ts = self.tile_size
            _pm = _sample_mask_2d.repeat_interleave(_ts, 0).repeat_interleave(_ts, 1)
            meta["tile_sample_mask"] = _pm[:height, :width]
            meta["tile_sample_ratio_eff"] = _ratio_eff
        return render_colors, render_depths, render_alphas, meta

    # ------------------------------------------------------------------
    # CBS (cube-based splatting) pipeline, A5/arch35 only. Same internal
    # channel-first contract as the 3dgs pipeline; selected by
    # ConfigData.render_backend == "cbs" in `rasterize`:
    #     sh_preprocess -> spherical_harmonics (colors + view-importance Vi)
    #     -> projection_three_dims_gaussian_fused (culling, RastCtx buffers)
    #     -> color_exposure -> cube_based_splatting (tile_size 16)
    # ------------------------------------------------------------------
    def _cbs_tile2image(self, rendered_image, B, C, height, width):
        """[B,C,nh,nw,ch,ts,ts] tile output -> [B,C,H,W,ch], cropped to the image."""
        ts = self.tile_size
        nh = self.tilenum_height
        nw = self.tilenum_width
        image = rendered_image.reshape(B, C, nh, nw, -1, ts, ts).permute(0, 1, 2, 5, 3, 6, 4)
        image = image.reshape(B, C, nh * ts, nw * ts, -1)
        return image[:, :, :height, :width, :]

    def _rasterization_cbs(
        self,
        gs: GaussianData,
        camera: CameraData,
        config: ConfigData,
        rast_ctx: Optional[RastCtx] = None
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], Dict]:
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
        if gs.features_do is not None and gs.features_ro is not None:
            # View-importance Vi: SH over channel 0 of the CBS Vi coefficients
            # (same semantics as the CBS reference `camera_sh[:, :k, 0:1]`).
            # The customer pipeline splits them into the degree-0 term
            # (`features_do`) and the higher orders (`features_ro`); recombine
            # to [K, 3, N] here. The SH degree follows the colors.
            vi_sh = torch.cat([gs.features_do, gs.features_ro], dim=0).contiguous()
            assert_check(vi_sh.shape[0] >= k,
                         f"Invalid shape for features_do/features_ro: {tuple(vi_sh.shape)}; expected [K>={k},3,N]")
            vi_coeffs = vi_sh[:k, 0:1, :].contiguous().unsqueeze(0)   # [B, k, 1, N]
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
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], Dict]:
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
                             else torch.full((1,), 0.1, dtype=torch.float32, device=device))

        block_dim = acl.get_device_capability(0, 1)[0]
        workspaces = rast_ctx.cbs_outputs_for(
            B, C, num_gs, self.tile_grid.shape[0], block_dim, device, color_dim=colors.shape[2])

        # Culling / backward flags follow the CBS reference pipeline: polynomial
        # culling with the fixed threshold (use_tightest_culling=False) and the
        # approximate backward (use_approximate_bwd=True).
        render_result, weight, alpha_tile = cube_based_splatting(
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
        # alpha 一等输出：[B,C,T,1,P] -> [B,H,W,1]（未 detach，供 mask 监督反传）。
        render_alphas = self._cbs_tile2image(alpha_tile, B, C, height, width)[0]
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
        return render_colors, render_depths, render_alphas, meta

    def _sample_tiles(self, tile_sums_3d, tile_sample_ratio):
        # Tile-overlap sampling: keep a rotating subset of tiles per step.
        # Zeroing a skipped tile's instance count removes its instances from
        # the sort/render fwd pipeline and from calc_render backward.
        # Count-based selection: keep round(ratio*T) tiles per step, so ANY
        # ratio works (not just 1/K grids; 0.75 really keeps 75%). _sel is
        # strictly increasing over [0,T) (uniform scatter); the persistent
        # cursor rotates the start by 1 per step, so every tile is kept in
        # exactly round(ratio*T) of every _n_tiles steps.
        if not 0.0 < tile_sample_ratio < 1.0:
            return tile_sums_3d, None, 1.0
        _n_tiles = tile_sums_3d.shape[-1]
        _n = max(1, int(round(tile_sample_ratio * _n_tiles)))
        _sel = (torch.arange(_n, device=tile_sums_3d.device) * _n_tiles) // _n
        _keep = torch.zeros(_n_tiles, dtype=torch.bool, device=tile_sums_3d.device)
        _keep[(_sel + self._sample_off) % _n_tiles] = True
        _ratio_eff = _n / _n_tiles
        self._sample_off = (self._sample_off + 1) % _n_tiles
        tile_sums_3d = tile_sums_3d * _keep.to(tile_sums_3d.dtype)
        _sample_mask_2d = _keep.view(self.tilenum_height, self.tilenum_width)
        return tile_sums_3d, _sample_mask_2d, _ratio_eff
