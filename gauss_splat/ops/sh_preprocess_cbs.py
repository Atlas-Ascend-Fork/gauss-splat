# coding=utf-8
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
from torch.autograd import Function

import gauss_splat.gsplat_c as _C


def _num_sh_coeffs(sh_degree: int) -> int:
    """Number of spherical-harmonics coefficients for a given degree: k=(degree+1)^2."""
    return (sh_degree + 1) ** 2


class ShPreprocess(Function):
    """
    Fused preprocessing for spherical harmonics input.

    In AscendC kernel:
        rays_d  [1, 3, N] = normalize(means [3, N] - camtoworlds[0, :3, 3])
        sh_coeffs [B, k, 3, N] = shs [B, K, 3, N][:, :k, :, :]  where k=(degree+1)^2
    """

    @staticmethod
    def forward(ctx,
                shs: torch.Tensor,            # [B, K, 3, N]
                sh_degree: int,
                camtoworlds: torch.Tensor,    # [C, 4, 4]
                means: torch.Tensor,          # [3, N]
                rays_d: torch.Tensor = None,      # [1, 3, N] ping-memory output buffer
                sh_coeffs: torch.Tensor = None,   # [B, k, 3, N] ping-memory output buffer
                v_means: torch.Tensor = None,     # [3, N] ping-memory output buffer
                v_camtoworlds: torch.Tensor = None):  # [C, 4, 4] ping-memory output buffer
        if rays_d is None:
            rays_d = torch.empty((1, 3, means.shape[1]), dtype=torch.float32, device=means.device)
        if sh_coeffs is None:
            sh_coeffs = torch.empty(
                (shs.shape[0], _num_sh_coeffs(sh_degree), 3, means.shape[1]),
                dtype=torch.float32, device=means.device
            )

        rays_d = _C.sh_preprocess_cbs(
            camtoworlds, means, rays_d
        )

        if v_means is None:
            v_means = torch.zeros((3, means.shape[1]), dtype=torch.float32, device=means.device)
        if v_camtoworlds is None:
            # pin-memory fallback shaped like camtoworlds [C, 4, 4]; callers (rasterizer)
            # should pass a preallocated ping buffer instead of re-allocating per call.
            v_camtoworlds = torch.zeros(
                camtoworlds.shape, dtype=torch.float32, device=camtoworlds.device
            )

        k = _num_sh_coeffs(sh_degree)
        # 保持 4D 切 k, 避免 [0] 降维再 unsqueeze 产生 NCL 格式(cat 时与 NCHW 冲突)
        sh_coeffs = shs[:, :k, :, :].contiguous()
        ctx.save_for_backward(shs)
        ctx.sh_degree = sh_degree
        ctx.k = _num_sh_coeffs(sh_degree)
        ctx.rays_d = rays_d
        ctx.camtoworlds = camtoworlds
        ctx.means = means
        ctx.v_means = v_means
        ctx.v_camtoworlds = v_camtoworlds

        return rays_d, sh_coeffs

    @staticmethod
    def backward(ctx, v_rays_d, v_sh_coeffs):
        shs = ctx.saved_tensors[0]
        k = ctx.k
        rays_d = ctx.rays_d
        camtoworlds = ctx.camtoworlds
        means = ctx.means

        v_means, v_camtoworlds = _C.sh_preprocess_bwd_cbs(
            means, camtoworlds, rays_d, v_rays_d, ctx.sh_degree,
            ctx.v_means, ctx.v_camtoworlds
        )

        # v_shs: reverse of slice shs[:, :k, :, :] (zero-init + scatter in PyTorch)
        v_shs = torch.zeros_like(shs)
        v_shs[:, :k, :, :] = v_sh_coeffs

        # forward inputs: (shs, sh_degree, camtoworlds, means, rays_d, sh_coeffs, v_means, v_camtoworlds)
        return v_shs, None, v_camtoworlds, v_means, None, None, None, None


sh_preprocess = ShPreprocess.apply
