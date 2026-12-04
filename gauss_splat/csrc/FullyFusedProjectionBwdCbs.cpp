/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include "OpApiCommon.h"
#include "functions.h"

using namespace NPU_NAME_SPACE;
using namespace std;

namespace {
static const int64_t MEANS_DIM = 3;
static const int64_t QUATS_DIM = 3;
static const int64_t SCALES_DIM = 3;
static const int64_t CONICS_DIM = 3;
static const int64_t VMEANS2D_DIM = 3;
static const int64_t VDEPTHS_DIM = 2;
static const int64_t VCONICS_DIM = 3;
static const int64_t VCOLORSCULLING_DIM = 3;
static const int64_t VOPACITIESCULLING_DIM = 2;
static const int64_t B_IDX = 0;
static const int64_t C_IDX = 1;
static const int64_t N_IDX = 2;
static const int64_t VPW_DIM = 3;
static const int64_t VQUATS_DIM = 4;
static const int64_t VSCALES_DIM = 3;
static const int64_t VCOLOR_DIM = 3;
static const int64_t OPACITIESIN_DIM = 2;
static const int64_t VI_DIM = 2;
static const int64_t SIGMA_DIM = 1;
static const int64_t DEPTHSCULLING_DIM = 2;
static const int64_t COMPENSATIONS_DIM = 2;
static const int64_t DENSE_DIM = 2;
static const int64_t CNT_DIM = 1;

} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> fully_fused_projection_bwd_cbs(
    const at::Tensor &means, const at::Tensor &quats, const at::Tensor &scales, const at::Tensor &conics,
    const at::Tensor &viewmats, const at::Tensor &Ks,
    const at::Tensor &v_means2d_culling, const at::Tensor &v_depths_culling,
    const at::Tensor &v_conics_culling, const at::Tensor &v_colors_culling,
    const at::Tensor &v_opacities_culling, const at::Tensor &v_vi_culling, const at::Tensor &opacities_in_culling,
    const at::Tensor &vi_culling, const at::Tensor &sigma_culling,
    const at::Tensor &depths_culling, const at::Tensor &compensations_or_ones,
    const at::Tensor &dense_indices, const at::Tensor &cnt_flat,
    int32_t dense_g, int32_t slice_count, int32_t batch_count, int32_t camera_count,
    int32_t max_compact_count, int32_t chunk_stride, int32_t total_tasks, int32_t scalar_one,
    int32_t feature2, int32_t feature3, int32_t feature4, int32_t view_cols, int32_t k_cols,
    int32_t if_depth_correct, int32_t image_width, int32_t image_height, int32_t color_dims,
    at::Tensor &v_pW, at::Tensor &v_quats, at::Tensor &v_scales, at::Tensor &v_colors, at::Tensor &v_opacities,
    at::Tensor &dL_dvi, at::Tensor &dL_dsigma, at::Tensor &v_viewmats,
    at::Tensor &v_ks)
{
    TORCH_CHECK(means.device().type() == at::kPrivateUse1, "Invalid device.");
    TORCH_CHECK(quats.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(scales.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(conics.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(viewmats.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(Ks.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(v_means2d_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(v_depths_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(v_conics_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(v_colors_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(v_opacities_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(v_vi_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(opacities_in_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(vi_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(sigma_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(depths_culling.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(compensations_or_ones.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(dense_indices.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(cnt_flat.device() == means.device(), "Inconsistent device.");

    auto device = means.device();

    TORCH_CHECK(means.dim() == MEANS_DIM, "means's dim should be 3.");
    TORCH_CHECK(quats.dim() == QUATS_DIM, "quats's dim should be 3.");
    TORCH_CHECK(scales.dim() == SCALES_DIM, "scales's dim should be 3.");
    TORCH_CHECK(conics.dim() == CONICS_DIM, "conics's dim should be 3.");
    TORCH_CHECK(v_means2d_culling.dim() == VMEANS2D_DIM, "v_means2d_culling's dim should be 3.");
    TORCH_CHECK(v_depths_culling.dim() == VDEPTHS_DIM, "v_depths_culling's dim should be 2.");
    TORCH_CHECK(v_conics_culling.dim() == VCONICS_DIM, "v_conics_culling's dim should be 3.");
    TORCH_CHECK(v_colors_culling.dim() == VCOLORSCULLING_DIM, "v_colors_culling's dim should be 3.");
    TORCH_CHECK(v_opacities_culling.dim() == VOPACITIESCULLING_DIM, "v_opacities_culling's dim should be 2.");
    TORCH_CHECK(v_vi_culling.dim() == VOPACITIESCULLING_DIM, "v_vi_culling's dim should be 2.");
    TORCH_CHECK(opacities_in_culling.dim() == OPACITIESIN_DIM, "opacities_in_culling's dim should be 2.");
    TORCH_CHECK(vi_culling.dim() == VI_DIM, "vi_culling's dim should be 2.");
    TORCH_CHECK(sigma_culling.dim() == SIGMA_DIM, "sigma_culling's dim should be 1.");
    TORCH_CHECK(depths_culling.dim() == DEPTHSCULLING_DIM, "depths_culling's dim should be 2.");
    TORCH_CHECK(compensations_or_ones.dim() == COMPENSATIONS_DIM, "compensations_or_ones's dim should be 2.");
    TORCH_CHECK(dense_indices.dim() == DENSE_DIM, "dense_indices's dim should be 2.");
    TORCH_CHECK(cnt_flat.dim() == CNT_DIM, "cnt_flat's dim should be 1.");

    // at::Tensor v_pW = at::zeros({batch_count, feature3, dense_g}, means.options().dtype(at::kFloat)).contiguous();
    // at::Tensor v_quats = at::zeros({batch_count, feature4, dense_g},
    //     means.options().dtype(at::kFloat)).contiguous();
    // at::Tensor v_scales = at::zeros({batch_count, feature3, dense_g},
    //     means.options().dtype(at::kFloat)).contiguous();
    // at::Tensor v_colors = at::zeros({batch_count, color_dims, dense_g},
    //     means.options().dtype(at::kFloat)).contiguous();
    // at::Tensor v_opacities = at::zeros({batch_count, dense_g}, means.options().dtype(at::kFloat)).contiguous();
    // at::Tensor dL_dvi = at::zeros({slice_count, dense_g}, means.options().dtype(at::kFloat)).contiguous();
    // at::Tensor dL_dsigma = at::zeros({slice_count, dense_g}, means.options().dtype(at::kFloat)).contiguous();

    EXEC_NPU_CMD(aclnnFullyFusedProjectionBwdCbs, means, quats, scales, conics, viewmats, Ks,
                 v_means2d_culling, v_depths_culling, v_conics_culling, v_colors_culling,
                 v_opacities_culling, v_vi_culling, opacities_in_culling, vi_culling, sigma_culling,
                 depths_culling, compensations_or_ones, dense_indices, cnt_flat,
                 dense_g, slice_count, batch_count, camera_count, max_compact_count,
                 chunk_stride, total_tasks, scalar_one, feature2, feature3, feature4, view_cols, k_cols,
                 if_depth_correct, image_width, image_height, color_dims,
                 v_pW, v_quats, v_scales, v_colors, v_opacities, dL_dvi, dL_dsigma, v_viewmats, v_ks);

    return std::make_tuple(
        v_pW,
        v_quats,
        v_scales,
        v_colors,
        v_opacities,
        dL_dvi,
        dL_dsigma,
        v_viewmats,
        v_ks);
}