/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// kernels/fused_ssim_backward/op_kernel/arch35/fused_ssim_backward.cpp
//
// fused_ssim_backward（arch35 / Ascend950PR / A5）kernel 入口
//
//   - RegBase 路线：计算热点为 __simd_vf__ 向量函数（fused_ssim_backward_vf.h），经 asc_vf_call 启动；
//     kernel 类 FusedSsimBackwardKernel（fused_ssim_backward.h）负责 TBuf 单缓冲（4 张系数图共用 patch）、
//     DataCopyPad、SetFlag / WaitFlag 手动同步；无跨 worker 同步、无 SyncAll、用户 workspace = 0。
//   - 单模板、单 TilingKey = 0（有 / 无 mask 共用同一路径，mask 已由 forward 乘入系数图 v_mu1/v_mu2/v_s12/v_s11 与 D）：
//     入口无模板参数，不使用 ASCENDC_TPL_*，host 以 SetTilingKey(0) 下发；
//     window_size 为运行时字段（VF 抽头循环上界），不进 TilingKey；不使用废弃宏 TILING_KEY_IS。
//   - Kernel 类型：KERNEL_TYPE_AIV_ONLY（纯 Vector），blockDim = GetCoreNumAiv()（host 侧）；
//     worker v = GetBlockIdx()，worker 数 V = GetBlockNum() × GetSubBlockNum()。
//   - 入参顺序 = IR 原型顺序 + workspace + tiling：x, y, weight, v_mu1, v_mu2, v_s12, v_s11, grad_score, dx, dy。
// =============================================================================

#include "kernel_operator.h"
#include "fused_ssim_backward.h"

__global__ __aicore__ void fused_ssim_backward(GM_ADDR x, GM_ADDR y, GM_ADDR weight, GM_ADDR v_mu1,
                                               GM_ADDR v_mu2, GM_ADDR v_s12, GM_ADDR v_s11, GM_ADDR grad_score,
                                               GM_ADDR dx, GM_ADDR dy, GM_ADDR workspace, GM_ADDR tiling)
{
    // 纯 Vector 算子，仅在 AIV 上运行；blockDim = GetCoreNumAiv()（host）
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GET_TILING_DATA(tilingData, tiling);

    AscendC::TPipe pipe;
    FusedSsimBackwardKernel op;
    op.Init(x, y, weight, v_mu1, v_mu2, v_s12, v_s11, grad_score, dx, dy, tilingData, &pipe);
    op.Process();
}
