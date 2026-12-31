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
#include "functions.h"
#include "OpApiCommon.h"

namespace {
constexpr uint32_t SH_TAIL_DIM = 3;
}

using namespace NPU_NAME_SPACE;
using namespace std;

at::Tensor spherical_harmonics_forward(at::Tensor& dirs, at::Tensor& coeffs, int32_t degrees_to_use)
{
    TORCH_CHECK(torch_npu::utils::is_npu(dirs), "dirs must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(coeffs), "coeffs must be NPU tensor");
    TORCH_CHECK(dirs.scalar_type() == at::kFloat,
        "dirs: float32 tensor expected but got a tensor with dtype: ", dirs.scalar_type());
    TORCH_CHECK(coeffs.scalar_type() == at::kFloat,
        "coeffs: float32 tensor expected but got a tensor with dtype: ", coeffs.scalar_type());

    TORCH_CHECK(dirs.dim() == 3, "dirs's dim should be 3.");
    TORCH_CHECK(coeffs.dim() == 4, "coeffs's dim should be 4.");

    // Pure channel-first op: dirs [B,3,N], coeffs [B,K,3,N].
    TORCH_CHECK(degrees_to_use >= 0 && degrees_to_use <= 4, "degrees_to_use must be in [0, 4].");
    uint32_t coeffsNum = coeffs.sizes()[1];
    if ((degrees_to_use + 1) * (degrees_to_use + 1) > coeffsNum) {
        AT_ERROR("Coeffs doesn't provide enough spherical harmonics bases functions to compute spherical harmonics.");
    }

    auto batchSize = dirs.sizes()[0];
    auto gaussianNum = dirs.sizes()[2];

    TORCH_CHECK(dirs.sizes()[1] == SH_TAIL_DIM,
        "The second dimension of Dirs Tensor Must be 3.");
    TORCH_CHECK(coeffs.sizes()[2] == SH_TAIL_DIM,
        "The third dimension of Coeffs Tensor Must be 3.");
    TORCH_CHECK(coeffs.sizes()[0] == batchSize, "dirs and coeffs batch size mismatch.");
    TORCH_CHECK(coeffs.sizes()[3] == gaussianNum, "dirs and coeffs gaussian count mismatch.");

    // The kernel writes every output element (all channels and all N tasks,
    // including the tail tile), so an empty allocation avoids a redundant
    // device-side memset kernel before every launch.
    at::Tensor output = at::empty({batchSize, SH_TAIL_DIM, gaussianNum},
                                  dirs.options().dtype(at::kFloat));
    EXEC_NPU_CMD(aclnnSphericalHarmonicsForward, dirs, coeffs, degrees_to_use, output);

    return output;
}