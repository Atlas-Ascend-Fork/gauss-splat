# coding=utf-8
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import gauss_splat.gsplat_c as _C
import torch
import torch_npu


# pylint: disable=too-many-arguments,huawei-too-many-arguments,too-many-return-values
def gaussian_filter_cbs(means,
            colors,
            quats,
            scales,
            det,
            depths,
            means2d,
            radius,
            conics,
            covars2d,
            opacities,
            compensations,
            vi,
            sigma,
            width,
            height,
            near_plane,
            far_plane,
            if_depth_correct,
            means_culling=None,
            colors_culling=None,
            quats_culling=None,
            scales_culling=None,
            means2d_culling=None,
            depths_culling=None,
            radius_culling=None,
            covars2d_culling=None,
            conics_culling=None,
            opacities_culling=None,
            vi_culling=None,
            compensations_culling=None,
            filter_float=None,
            cnt_float=None,
            dense_indices=None,
            proj_filter_packed=None):
    B = det.shape[0]
    C = det.shape[1]
    N = det.shape[2]
    color_dims = colors.shape[1]
    proj_filter_packed_dim = (N + 7) // 8
    dtype = means.dtype
    device = means.device

    if means_culling is None:
        means_culling = torch.empty((B, C, color_dims, N), dtype=dtype, device=device)
    if colors_culling is None:
        colors_culling = torch.empty((B, C, 7, N), dtype=dtype, device=device)
    if quats_culling is None:
        quats_culling = torch.empty((B, C, 4, N), dtype=dtype, device=device)
    if scales_culling is None:
        scales_culling = torch.empty((B, C, color_dims, N), dtype=dtype, device=device)
    if means2d_culling is None:
        means2d_culling = torch.empty((B, C, 2, N), dtype=dtype, device=device)
    if depths_culling is None:
        depths_culling = torch.empty((B, C, N), dtype=dtype, device=device)
    if radius_culling is None:
        radius_culling = torch.empty((B, C, 2, N), dtype=dtype, device=device)
    if covars2d_culling is None:
        covars2d_culling = torch.empty((B, C, color_dims, N), dtype=dtype, device=device)
    if conics_culling is None:
        conics_culling = torch.empty((B, C, color_dims, N), dtype=dtype, device=device)
    if opacities_culling is None:
        opacities_culling = torch.empty((B, C, N), dtype=dtype, device=device)
    if vi_culling is None:
        vi_culling = torch.empty((B, C, N), dtype=dtype, device=device)
    if compensations_culling is None:
        compensations_culling = torch.empty((B, C, N), dtype=dtype, device=device)
    if filter_float is None:
        filter_float = torch.zeros((B, C, N), dtype=dtype, device=device)
    if cnt_float is None:
        cnt_float = torch.zeros((B, C), dtype=dtype, device=device)
    if dense_indices is None:
        dense_indices = torch.empty((B, C, N), dtype=torch.int32, device=device)
    if proj_filter_packed is None:
        proj_filter_packed = torch.empty((B, C, proj_filter_packed_dim), dtype=torch.uint8, device=device)

    means_culling, colors_culling, quats_culling, scales_culling, means2d_culling, depths_culling, \
        radius_culling, covars2d_culling, conics_culling, opacities_culling, vi_culling, \
        compensations_culling, filter_float, cnt_float, dense_indices, proj_filter_packed = \
        _C.gaussian_filter_cbs(
            means,
            colors,
            quats,
            scales,
            det,
            depths,
            means2d,
            radius,
            conics,
            covars2d,
            opacities,
            compensations,
            vi,
            sigma,
            float(width),
            float(height),
            near_plane,
            far_plane,
            if_depth_correct,
            means_culling,
            colors_culling,
            quats_culling,
            scales_culling,
            means2d_culling,
            depths_culling,
            radius_culling,
            covars2d_culling,
            conics_culling,
            opacities_culling,
            vi_culling,
            compensations_culling,
            filter_float,
            cnt_float,
            dense_indices,
            proj_filter_packed)
    cnt = cnt_float.to(torch.int32)
    return  means_culling, colors_culling, quats_culling, scales_culling, means2d_culling, depths_culling, radius_culling,\
        covars2d_culling, conics_culling, opacities_culling, vi_culling, compensations_culling, filter_float, cnt
