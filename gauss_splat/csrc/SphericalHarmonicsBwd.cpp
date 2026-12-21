/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
static const int64_t DIRS_DIM = 3;
static const int64_t COEFFS_DIM = 4;
static const int64_t VCOLORS_DIM = 3;
static const int64_t DIRS_ELEMENT = 3;
static const int64_t VCOLORS_IDX = 1;
static const int64_t B_IDX = 0;

} // namespace
std::tuple<at::Tensor, at::Tensor> spherical_harmonics_bwd(at::Tensor &dirs, at::Tensor &coeffs, at::Tensor &v_colors,
                                                           int degree)
{
    TORCH_CHECK(dirs.device().type() == at::kPrivateUse1, "Invalid device.");
    TORCH_CHECK(coeffs.device() == dirs.device(), "Inconsistent device.");
    TORCH_CHECK(v_colors.device() == dirs.device(), "Inconsistent device.");

    TORCH_CHECK(dirs.dim() == DIRS_DIM, "dirs's dim should be 3.");
    TORCH_CHECK(coeffs.dim() == COEFFS_DIM, "coeffs's dim should be 4.");
    TORCH_CHECK(v_colors.dim() == VCOLORS_DIM, "v_colors's dim should be 3.");

    // Pure channel-first op: dirs [B,3,N], coeffs [B,K,C,N], v_colors [B,C,N].
    // The channel count C is generic in the aclnn kernel (3 for RGB colors,
    // 1 for the CBS view-importance coefficients).
    int64_t batchSize = dirs.sizes()[B_IDX];
    int64_t coeffsNum = coeffs.sizes()[1];
    int64_t channelNum = coeffs.sizes()[2];
    int64_t gaussianNum = dirs.sizes()[2];

    TORCH_CHECK(degree >= 0 && degree <= 4, "invalid degree.");
    TORCH_CHECK(coeffsNum == (degree + 1) * (degree + 1), "invalid degree.");
    TORCH_CHECK(dirs.sizes()[1] == DIRS_ELEMENT, "dirs's second dim should be 3.");
    TORCH_CHECK(channelNum >= 1, "coeffs's third dim should be >= 1.");
    TORCH_CHECK(v_colors.sizes()[VCOLORS_IDX] == channelNum, "v_colors's second dim should equal coeffs's third dim.");
    TORCH_CHECK(coeffs.sizes()[0] == batchSize, "dirs and coeffs batch size mismatch.");
    TORCH_CHECK(coeffs.sizes()[3] == gaussianNum, "dirs and coeffs gaussian count mismatch.");
    TORCH_CHECK(v_colors.sizes()[0] == batchSize, "dirs and v_colors batch size mismatch.");
    TORCH_CHECK(v_colors.sizes()[2] == gaussianNum, "dirs and v_colors gaussian count mismatch.");

    at::Tensor v_dirs = at::zeros({batchSize, DIRS_DIM, gaussianNum}, dirs.options().dtype(at::kFloat)).contiguous();
    at::Tensor v_coeffs = at::zeros({batchSize, coeffsNum, channelNum, gaussianNum},
                                    dirs.options().dtype(at::kFloat)).contiguous();

    EXEC_NPU_CMD(aclnnSphericalHarmonicsBwd, dirs, coeffs, v_colors, degree, v_dirs, v_coeffs);

    return std::tie(v_dirs, v_coeffs);
}