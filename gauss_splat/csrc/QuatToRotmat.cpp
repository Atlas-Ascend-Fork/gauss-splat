/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "functions.h"
#include "OpApiCommon.h"

using namespace NPU_NAME_SPACE;

namespace {
constexpr int64_t BATCH_SIZE_INDEX = 0;
constexpr int64_t QUAT_CHANNEL_INDEX = 1;
constexpr int64_t GAUSSIAN_NUM_INDEX = 2;
constexpr int64_t QUAT_RANK = 3;
constexpr int64_t QUAT_CHANNEL_NUM = 4;

constexpr int64_t ROTMAT_ROW_INDEX = 1;
constexpr int64_t ROTMAT_COL_INDEX = 2;
constexpr int64_t ROTMAT_GAUSSIAN_NUM_INDEX = 3;
constexpr int64_t ROTMAT_RANK = 4;
constexpr int64_t ROTMAT_ROW_NUM = 3;
constexpr int64_t ROTMAT_COL_NUM = 3;
}  // namespace

// Host-side wrapper of aclnnQuatToRotmatFwd: quat (B, 4, N) wxyz channel-first -> rotmat (B, 3, 3, N).
// Pure host-side checks + output allocation; all numerics live in the aclnn kernel (A5/arch35 only).
at::Tensor quat_to_rotmat_fwd(const at::Tensor& quat)
{
    TORCH_CHECK(torch_npu::utils::is_npu(quat), "quat must be NPU tensor");
    TORCH_CHECK(quat.scalar_type() == at::kFloat,
        "quat: float32 tensor expected but got a tensor with dtype: ", quat.scalar_type());
    TORCH_CHECK(quat.dim() == QUAT_RANK && quat.size(QUAT_CHANNEL_INDEX) == QUAT_CHANNEL_NUM,
        "quat must have shape (B, 4, N) with wxyz channels, but got ", quat.sizes());
    TORCH_CHECK(quat.size(BATCH_SIZE_INDEX) >= 1 && quat.size(GAUSSIAN_NUM_INDEX) >= 1,
        "quat batch size B and gaussian number N must be >= 1, but got ", quat.sizes());
    TORCH_CHECK(quat.is_contiguous(), "quat must be contiguous");

    const int64_t batch_size = quat.size(BATCH_SIZE_INDEX);
    const int64_t gaussian_num = quat.size(GAUSSIAN_NUM_INDEX);
    TORCH_CHECK(batch_size <= static_cast<int64_t>(INT32_MAX) / gaussian_num,
        "quat: B * N must be <= INT32_MAX, but got B=", batch_size, " N=", gaussian_num);

    at::Tensor rotmat =
        at::zeros({batch_size, ROTMAT_ROW_NUM, ROTMAT_COL_NUM, gaussian_num}, quat.options().dtype(at::kFloat));
    EXEC_NPU_CMD(aclnnQuatToRotmatFwd, quat, rotmat);
    return rotmat;
}

// Host-side wrapper of aclnnQuatToRotmatBwd: quat (B, 4, N) + v_rotmat (B, 3, 3, N) -> v_quat (B, 4, N).
at::Tensor quat_to_rotmat_bwd(const at::Tensor& quat, const at::Tensor& v_rotmat)
{
    TORCH_CHECK(torch_npu::utils::is_npu(quat), "quat must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(v_rotmat), "v_rotmat must be NPU tensor");
    TORCH_CHECK(quat.scalar_type() == at::kFloat,
        "quat: float32 tensor expected but got a tensor with dtype: ", quat.scalar_type());
    TORCH_CHECK(v_rotmat.scalar_type() == at::kFloat,
        "v_rotmat: float32 tensor expected but got a tensor with dtype: ", v_rotmat.scalar_type());
    TORCH_CHECK(quat.dim() == QUAT_RANK && quat.size(QUAT_CHANNEL_INDEX) == QUAT_CHANNEL_NUM,
        "quat must have shape (B, 4, N) with wxyz channels, but got ", quat.sizes());
    TORCH_CHECK(v_rotmat.dim() == ROTMAT_RANK && v_rotmat.size(ROTMAT_ROW_INDEX) == ROTMAT_ROW_NUM &&
        v_rotmat.size(ROTMAT_COL_INDEX) == ROTMAT_COL_NUM,
        "v_rotmat must have shape (B, 3, 3, N), but got ", v_rotmat.sizes());
    TORCH_CHECK(quat.size(BATCH_SIZE_INDEX) == v_rotmat.size(BATCH_SIZE_INDEX) &&
        quat.size(GAUSSIAN_NUM_INDEX) == v_rotmat.size(ROTMAT_GAUSSIAN_NUM_INDEX),
        "quat and v_rotmat must share the same B and N (no broadcasting), but got quat ", quat.sizes(),
        " and v_rotmat ", v_rotmat.sizes());
    TORCH_CHECK(quat.size(BATCH_SIZE_INDEX) >= 1 && quat.size(GAUSSIAN_NUM_INDEX) >= 1,
        "quat batch size B and gaussian number N must be >= 1, but got ", quat.sizes());
    TORCH_CHECK(quat.is_contiguous(), "quat must be contiguous");
    TORCH_CHECK(v_rotmat.is_contiguous(), "v_rotmat must be contiguous");

    const int64_t batch_size = quat.size(BATCH_SIZE_INDEX);
    const int64_t gaussian_num = quat.size(GAUSSIAN_NUM_INDEX);
    TORCH_CHECK(batch_size <= static_cast<int64_t>(INT32_MAX) / gaussian_num,
        "quat: B * N must be <= INT32_MAX, but got B=", batch_size, " N=", gaussian_num);

    at::Tensor v_quat = at::zeros({batch_size, QUAT_CHANNEL_NUM, gaussian_num}, quat.options().dtype(at::kFloat));
    EXEC_NPU_CMD(aclnnQuatToRotmatBwd, quat, v_rotmat, v_quat);
    return v_quat;
}
