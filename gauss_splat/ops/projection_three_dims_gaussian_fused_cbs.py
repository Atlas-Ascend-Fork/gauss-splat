# coding=utf-8
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
from torch.autograd import Function
import torch.nn.functional as F

import gauss_splat.gsplat_c as _C

# A5 capability comes from the compiled extension itself (pybind attr),
# replacing the source-repo chip probing helper of the cbs repo.
_USE_ARCH35 = bool(getattr(_C, "use_arch35", False))


class ProjectionThreeDimsGaussianFused(Function):
    @staticmethod
    # pylint: disable=too-many-arguments,huawei-too-many-arguments,too-many-return-values
    def forward(ctx,
                means: torch.Tensor,
                colors: torch.Tensor,
                covars: torch.Tensor = None,
                quat: torch.Tensor = None,
                scales: torch.Tensor = None,
                opacities: torch.Tensor = None,
                viewmats: torch.Tensor = None,
                ks: torch.Tensor = None,
                vi: torch.Tensor = None,
                sigma: torch.Tensor = None,
                width: int = 0,
                height: int = 0,
                eps: float = 0.3,
                near_plane: float = 0.01,
                far_plane: float = 1e10,
                calc_compensations: bool = False,
                if_depth_correct: bool = False,
                camera_model: str = "pinhole",
                means2d: torch.Tensor = None,
                depths: torch.Tensor = None,
                conics: torch.Tensor = None,
                compensations: torch.Tensor = None,
                det: torch.Tensor = None,
                radius: torch.Tensor = None,
                covars2d: torch.Tensor = None,
                proj_filter: torch.Tensor = None,
                cnt_float: torch.Tensor = None,
                dense_indices: torch.Tensor = None,
                proj_filter_packed: torch.Tensor = None,
                v_pw: torch.Tensor = None,
                v_quats: torch.Tensor = None,
                v_scales: torch.Tensor = None,
                v_colors: torch.Tensor = None,
                v_opacities: torch.Tensor = None,
                dL_dvi: torch.Tensor = None,
                dL_dsigma: torch.Tensor = None,

                v_viewmats: torch.Tensor = None,
                v_ks: torch.Tensor = None,
                means_culling: torch.Tensor = None,
                colors_culling: torch.Tensor = None,
                quats_culling: torch.Tensor = None,
                scales_culling: torch.Tensor = None,
                means2d_culling: torch.Tensor = None,
                depths_culling: torch.Tensor = None,
                radius_culling: torch.Tensor = None,
                covars2d_culling: torch.Tensor = None,
                conics_culling: torch.Tensor = None,
                opacities_culling: torch.Tensor = None,
                vi_culling: torch.Tensor = None,
                compensations_culling: torch.Tensor = None,
                filter_float_out: torch.Tensor = None,
                cnt_float_out: torch.Tensor = None,
                dense_indices_out: torch.Tensor = None,
                proj_filter_packed_out: torch.Tensor = None,
                alpha_max_out: torch.Tensor = None,
                v_means2d_abs: torch.Tensor = None,
                ):

        if quat is not None:
            if scales is None:
                raise ValueError("'quat' and 'scales' are required together.")
            if covars is not None:
                raise ValueError("Invalid parameter combination: 'covars' \
                                 and ('quat', 'scales')pair are mutually exclusive.")


            if not _USE_ARCH35:
                covars = _C.quat_scales_to_covars(quat, scales)
        else:
            covars = covars.permute((0, 2, 3, 1)).contiguous()



        if covars is None:
            _covars = torch.empty(0, dtype=quat.dtype, device=quat.device)
            _quat, _scales = quat, scales
        else:
            _covars = covars
            _quat = torch.empty((means.shape[0], 4, means.shape[2]), dtype=means.dtype, device=means.device)
            _scales = torch.empty((means.shape[0], 3,means.shape[2]), dtype=means.dtype, device=means.device)

        means2d, depths, conics, compensations, det, radius, covars2d = \
            _C.projection_three_dims_gaussian_forward_cbs(
                means,
                _covars,
                opacities,
                viewmats,
                ks,
                _quat,
                _scales,
                width,
                height,
                eps,
                calc_compensations,
                camera_model,
                _USE_ARCH35,
                means2d,
                depths,
                conics,
                compensations,
                det,
                radius,
                covars2d
        )
        
        det = det.squeeze(-2)
        depths = depths.squeeze(-2)
        B, C, N = det.shape
        if calc_compensations:
            compensations = compensations.squeeze(-2)
        else:
            compensations = torch.ones(B, C, N, dtype=torch.float32, device=quat.device)

        # if if_depth_correct: depth_correct is applied INSIDE gaussian_filter kernel
        #   to vi only (vi_culling = vi * max(0, 1 - depth/sigma)); host passes raw vi.
        if_depth_correct_float = float(1.0 if if_depth_correct else 0.0)
        color_dims = colors.shape[1]
        proj_filter_packed_dim = (N + 7) // 8
        dtype = means.dtype
        device = means.device

        means_culling, colors_culling, quats_culling, scales_culling, means2d_culling, depths_culling, \
            radius_culling, covars2d_culling, conics_culling, opacities_culling, vi_culling, \
            compensations_culling, filter_float, cnt_float, dense_indices, proj_filter_packed_out = \
            _C.gaussian_filter_cbs(
                    means,
                    colors,
                    _quat,
                    _scales,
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
                    if_depth_correct_float,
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
                    filter_float_out,
                    cnt_float_out,
                    dense_indices_out,
                    proj_filter_packed_out)
        cnt = cnt_float.to(torch.int32)
        colors_culling = colors_culling[..., :color_dims, :].contiguous()

        if calc_compensations:
            ctx.save_for_backward(means_culling, quats_culling, scales_culling, conics_culling, viewmats, ks, 
            filter_float, compensations_culling, opacities_culling, vi_culling, depths_culling, cnt, dense_indices,
            v_pw, v_quats, v_scales, v_colors, v_opacities, dL_dvi, dL_dsigma, v_viewmats, v_ks)
        else:
            ctx.save_for_backward(means_culling, quats_culling, scales_culling, conics_culling, viewmats, ks,
            filter_float, None, opacities_culling, vi_culling, depths_culling, cnt, dense_indices,
            v_pw, v_quats, v_scales, v_colors, v_opacities, dL_dvi, dL_dsigma, v_viewmats, v_ks)
        ctx.width = width
        ctx.height = height
        ctx.if_depth_correct_float = if_depth_correct_float
        ctx.sigma = sigma
        ctx.color_dims = color_dims
        ctx.v_means2d_abs = v_means2d_abs
        ctx.alpha_max_out = alpha_max_out

        return means2d_culling, depths_culling, conics_culling, opacities_culling,\
            radius_culling, covars2d_culling, colors_culling, cnt, filter_float, vi_culling

    @staticmethod
    # pylint: disable=too-many-arguments,huawei-too-many-arguments,too-many-return-values
    def backward(
        ctx, *v_args
    ):
        means, quats, scales, conics, viewmats, ks, filter_float, compensations, opacities, vi, depths, cnt, \
        dense_indices, v_pw, v_quats, v_scales, v_colors, v_opacities, dL_dvi, dL_dsigma, \
        v_viewmats, v_ks = ctx.saved_tensors
        if_depth_correct = ctx.if_depth_correct_float
        # sigma = torch.tensor([ctx.sigma], dtype=means.dtype, device=means.device)
        width = ctx.width
        height = ctx.height
        v_means2d, v_depths, v_conics, v_opacities_culling, v_radii, v_covar2d, v_colors_culling, v_cnt, _v_proj_filter, v_vi_culling = v_args

        if quats is None or quats.numel() == 0:
            # covars-direct path saved None for quat/scales: nothing to
            # differentiate w.r.t. quat/scales. Training uses the quat/scales path.
            raise RuntimeError(
                "covars-direct path does not support backward (no quat/scales "
                "to differentiate); use the quat/scales path for training.")
        # Prepare inputs for fully_fused_projection_bwd
        batch_count, camera_count, n = means.shape[0], viewmats.shape[1], means.shape[3]
        color_dims = ctx.color_dims
        slice_count = batch_count * camera_count
        # Reshape tensors from [B, C, dim, N] to [B*C, dim, N]
        means = means.reshape(slice_count, 3, n)
        quats = quats.reshape(slice_count, 4, n)
        scales = scales.reshape(slice_count, 3, n)
        conics = conics.reshape(slice_count, 3, n)
        viewmats = viewmats.reshape(slice_count, 16)
        ks = ks.reshape(slice_count, 9)
        v_means2d = v_means2d.reshape(slice_count, 2, n)
        v_depths = v_depths.reshape(slice_count, n)
        v_conics = v_conics.reshape(slice_count, 3, n)
        v_colors_culling = v_colors_culling.reshape(slice_count, color_dims, n)
        v_opacities_culling = v_opacities_culling.reshape(slice_count, n)
        if v_vi_culling is None:
            v_vi_culling = torch.zeros(slice_count, n, dtype=torch.float32, device=means.device)
        else:
            v_vi_culling = v_vi_culling.reshape(slice_count, n).contiguous()
        opacities = opacities.reshape(slice_count, n)
        vi = vi.reshape(slice_count, n)
        depths = depths.reshape(slice_count, n)
        dense_indices = dense_indices.reshape(slice_count, n)
        
        feature2 = 2
        feature3 = 3  # means dim
        feature4 = 4  # quats dim

        # Build dense_indices and cnt_flat
        cnt_flat = cnt.view(-1).int()

        # Get max compact count from cnt
        max_count = 0
        for b_idx in range(batch_count):
            for c_idx in range(camera_count):
                compact_count = int(cnt[b_idx, c_idx].item())
                if compact_count > max_count:
                    max_count = compact_count
        max_compact_count = max(1, max_count)

        chunk_stride = max(1, (max_compact_count + 63) // 64)
        total_tasks = slice_count * chunk_stride
        scalar_one = 1
        view_cols = 16
        k_cols = 9
        dense_g = n

        # v_viewmats/v_ks are atomic-add destinations in the fused kernel.
        # Their storage is supplied by the caller and must be contiguous. Both
        # flattened storage ([B*C, 16]/[B*C, 9]) and matrix-shaped storage
        # ([B, C, 4, 4]/[B, C, 3, 3]) are accepted here.
        if v_viewmats is None or v_ks is None:
            raise RuntimeError(
                "fully_fused_projection_bwd requires caller-provided "
                "v_viewmats and v_ks workspaces")
        if not v_viewmats.is_contiguous() or not v_ks.is_contiguous():
            raise RuntimeError("v_viewmats and v_ks workspaces must be contiguous")
        if v_viewmats.numel() != slice_count * view_cols:
            raise RuntimeError(
                f"v_viewmats must contain {slice_count * view_cols} elements, "
                f"but got {v_viewmats.numel()}")
        if v_ks.numel() != slice_count * k_cols:
            raise RuntimeError(
                f"v_ks must contain {slice_count * k_cols} elements, "
                f"but got {v_ks.numel()}")
        v_viewmats_flat = v_viewmats.view(slice_count, view_cols)
        v_ks_flat = v_ks.view(slice_count, k_cols)

        # Prepare compensations_or_ones
        if compensations is not None:
            compensations_or_ones = compensations.reshape(slice_count, n)
        else:
            compensations_or_ones = torch.ones_like(depths)


        alpha_max_out = ctx.alpha_max_out
        v_means2d_abs = ctx.v_means2d_abs
        assert alpha_max_out.is_contiguous()
        assert v_means2d_abs.is_contiguous()

        gs_num = v_pw.shape[-1]
        if v_means2d_abs is not None and alpha_max_out is not None:
            color_dims += 3
            alpha_max_out_stried = torch.as_strided(
                alpha_max_out,
                size=(slice_count, 1, n),
                stride=(n, n, 1)
            )


            v_means2d_abs_stried = torch.as_strided(
                v_means2d_abs,
                size=(slice_count, 2, n),
                stride=(n*2, n, 1)
            )
        # if n * 2 - gs_num > 0:
        #     print(f"0,0,1,{n * 2 - gs_num}")
        #     print((v_means2d_abs[0, 0, 1, n * 2 - gs_num:] != 0).any())
        # else:
        #     print(f"0,0,0,{n * 2 - gs_num}")
        #     print((v_means2d_abs[0, 0, 0, n * 2:] != 0).any())
        # print(v_means2d_abs_stried)

        v_colors_culling = torch.cat((v_colors_culling, alpha_max_out_stried, v_means2d_abs_stried), dim=1)

        v_pw.zero_()
        v_quats.zero_()
        v_scales.zero_()
        v_colors.zero_()
        v_opacities.zero_()
        dL_dvi.zero_()
        dL_dsigma.zero_()
        v_viewmats_flat.zero_()
        v_ks_flat.zero_()
        v_pw, v_quats, v_scales, v_colors, v_opacities, dL_dvi, dL_dsigma, \
        v_viewmats_flat, v_ks_flat = \
            _C.fully_fused_projection_bwd_cbs(
                means,
                quats,
                scales,
                conics,
                viewmats,
                ks,
                v_means2d,
                v_depths,
                v_conics,
                v_colors_culling,
                v_opacities_culling,
                v_vi_culling,
                opacities,
                vi,
                ctx.sigma,
                depths,
                compensations_or_ones,
                dense_indices,
                cnt_flat,
                dense_g,
                slice_count,
                batch_count,
                camera_count,
                max_compact_count,
                chunk_stride,
                total_tasks,
                scalar_one,
                feature2,
                feature3,
                feature4,
                view_cols,
                k_cols,
                1 if if_depth_correct else 0,
                width,
                height,
                color_dims,
                v_pw,
                v_quats,
                v_scales,
                v_colors,
                v_opacities,
                dL_dvi,
                dL_dsigma,
                v_viewmats_flat,
                v_ks_flat
        )
        dL_dvi = dL_dvi.reshape(batch_count, camera_count, n)
        # v3: C++ bwd scatters the vi gradient (v_vi_culling) into dL_dvi inside
        # the kernel via AtomicAdd on dL_dvi at dense_indices positions, so the 
        # previous host-side scatter_add is removed.
        ctx.alpha_max_out.copy_(v_colors[:, 3:4, :].contiguous().view(batch_count, camera_count, -1))
        ctx.v_means2d_abs.copy_(v_colors[:, 4:6, :].contiguous().view(batch_count, camera_count, 2, -1))
        grads_sigma = None
        if if_depth_correct:
            # dc = max(0, 1-depth/sigma) folded into fwd vi_culling; the projection bwd
            # kernel (_simt) applies dc to dL/dvi_culling and aggregates dL/dsigma via
            # global atomic into dL_dsigma[0]. Python reads that scalar (shape must
            # match sigma's [1]).
            grads_sigma = dL_dsigma[0, 0].unsqueeze(0)
        # grads = [None] * 52
        grads = [None] * 56
        grads[0] = v_pw           # means
        grads[1] = v_colors[:, :3, :].contiguous()       # colors
        # 2: covars
        grads[3] = v_quats        # quat
        grads[4] = v_scales       # scales
        grads[5] = v_opacities    # opacities
        grads[6] = v_viewmats_flat.view(batch_count, camera_count, 4, 4)
        grads[7] = v_ks_flat.view(batch_count, camera_count, 3, 3)
        # 6: viewmats, 7: ks
        grads[8] = dL_dvi         # vi
        grads[9] = grads_sigma      # sigma (trainable) if sigma.requires_grad else None
        # 10-36: width, height, eps, near_plane, far_plane, calc_compensations,
        #        if_depth_correct, camera_model, means2d, depths, conics,
        #        compensations, det, radius, covars2d, proj_filter,
        #        cnt_float, dense_indices, proj_filter_packed,
        #        v_pw, v_quats, v_scales, v_colors, v_opacities, dL_dvi, dL_dsigma
        # 37-51: means_culling .. proj_filter_packed_out (new filter output buffers)
        return tuple(grads)

projection_three_dims_gaussian_fused_cbs = ProjectionThreeDimsGaussianFused.apply

