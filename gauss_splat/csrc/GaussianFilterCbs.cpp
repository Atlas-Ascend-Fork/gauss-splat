/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <iostream>
#include "OpApiCommon.h"
#include "functions.h"

using namespace NPU_NAME_SPACE;
using namespace std;

namespace {
static const int64_t MEANS_DIM = 3;
static const int64_t COLORS_DIM = 3;
static const int64_t QUAT_DIM = 3;
static const int64_t SCALE_DIM = 3;
static const int64_t DET_DIM = 3;
static const int64_t OPACITIES_DIM = 2;
static const int64_t MEANS2D_DIM = 4;
static const int64_t VI_DIM = 3;
static const int64_t SIGMA_DIM = 3;
static const int64_t DEPTH_DIM = 3;
static const int64_t RADIUS_DIM = 4;
static const int64_t CONICS_DIM = 4;
static const int64_t COVARS2D_DIM = 4;

static const int64_t QUAT_ELEM = 4;
static const int64_t MEANS2D_ELEM = 2;
static const int64_t RADIUS_ELEM = 2;
static const int64_t COLORS_CULLING_ELEM = 7;
static const int64_t SIGMA_LEN = 1;
static const int64_t PACKED_ALIGN = 8;
static const int64_t PACKED_PAD = 7;

static const int64_t B_IDX = 0;
static const int64_t C_IDX = 1;
static const int64_t N_IDX = 2;
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
gaussian_filter_cbs(const at::Tensor &means, const at::Tensor &colors, const at::Tensor &quats, const at::Tensor &scales, const at::Tensor &det, const at::Tensor &depths, const at::Tensor &means2d,
                const at::Tensor &radius, const at::Tensor &conics, const at::Tensor &covars2d, const at::Tensor &opacities,
                const at::optional<at::Tensor> &compensations, const at::Tensor &vi, const at::Tensor &sigma,
                float width, float height, float near_plane,
                float far_plane, float if_depth_correct,
                at::Tensor &means_culling, at::Tensor &colors_culling, at::Tensor &quats_culling,
                at::Tensor &scales_culling, at::Tensor &means2d_culling, at::Tensor &depths_culling,
                at::Tensor &radius_culling, at::Tensor &covars2d_culling, at::Tensor &conics_culling,
                at::Tensor &opacities_culling, at::Tensor &vi_culling, at::Tensor &compensations_culling,
                at::Tensor &filter_float, at::Tensor &cnt_float, at::Tensor &dense_indices, at::Tensor &proj_filter_packed)
{
    TORCH_CHECK(means.device().type() == at::kPrivateUse1, "Invalid device.");
    TORCH_CHECK(colors.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(quats.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(scales.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(det.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(depths.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(means2d.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(radius.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(conics.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(covars2d.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(opacities.device() == means.device(), "Inconsistent device.");
    TORCH_CHECK(vi.device() == means.device(), "Inconsistent device.");

    TORCH_CHECK(means.dim() == MEANS_DIM, "means's dim should be 3.");
    TORCH_CHECK(colors.dim() == COLORS_DIM, "colors's dim should be 3.");
    TORCH_CHECK(quats.dim() == QUAT_DIM, "quats's dim should be 3.");
    TORCH_CHECK(scales.dim() == SCALE_DIM, "scales's dim should be 3.");
    TORCH_CHECK(det.dim() == DET_DIM, "det's dim should be 3.");
    TORCH_CHECK(depths.dim() == DEPTH_DIM, "depths's dim should be 3.");
    TORCH_CHECK(means2d.dim() == MEANS2D_DIM, "means2d's dim should be 4.");
    TORCH_CHECK(radius.dim() == RADIUS_DIM, "radius's dim should be 4.");
    TORCH_CHECK(conics.dim() == CONICS_DIM, "conics's dim should be 4.");
    TORCH_CHECK(covars2d.dim() == COVARS2D_DIM, "covars2d's dim should be 4.");
    TORCH_CHECK(opacities.dim() == OPACITIES_DIM, "opacities's dim should be 2.");
    TORCH_CHECK(vi.dim() == VI_DIM, "vi's dim should be 3.");

    double d_width = static_cast<double>(width);
    double d_height = static_cast<double>(height);
    double d_near_plane = static_cast<double>(near_plane);
    double d_far_plane = static_cast<double>(far_plane);
    double d_if_depth_correct = static_cast<double>(if_depth_correct);
    int64_t batchSize = det.sizes()[B_IDX];
    int64_t cameraNum = det.sizes()[C_IDX];
    int64_t gaussianNum = det.sizes()[N_IDX];

    int64_t color_dims = colors.sizes()[1];
    int64_t proj_filter_packed_dim = (gaussianNum + PACKED_PAD) / PACKED_ALIGN;

    EXEC_NPU_CMD(aclnnGaussianFilterCbs, means, colors, quats, scales, det, depths, means2d, radius, conics, covars2d, opacities,
                 compensations, vi, sigma, batchSize, cameraNum, gaussianNum, d_width, d_height, d_near_plane,
                 d_far_plane, d_if_depth_correct, color_dims, SIGMA_LEN, proj_filter_packed_dim,
                 means_culling, colors_culling, quats_culling, scales_culling, means2d_culling,
                 depths_culling, radius_culling, covars2d_culling, conics_culling, opacities_culling,
                 vi_culling, compensations_culling, filter_float, cnt_float, dense_indices, proj_filter_packed);

    return std::make_tuple(means_culling, colors_culling, quats_culling, scales_culling, means2d_culling,
                           depths_culling, radius_culling, covars2d_culling, conics_culling, opacities_culling,
                           vi_culling, compensations_culling, filter_float, cnt_float, dense_indices, proj_filter_packed);
}
