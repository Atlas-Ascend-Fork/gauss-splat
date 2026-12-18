/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// kernels/fused_ssim_forward/op_kernel/arch35/fused_ssim_forward.cpp
//
// fused_ssim_forward（arch35 / Ascend950PR / A5）kernel 入口
//
//   - RegBase 路线：计算热点为 __simd_vf__ 向量函数（fused_ssim_forward_vf.h），经 asc_vf_call 启动；
//     kernel 类 FusedSsimForwardKernel<HAS_MASK>（fused_ssim_forward.h）负责 TBuf 单缓冲、DataCopyPad、
//     SetFlag / WaitFlag 手动同步与 SyncAll 跨 worker 归约。
//   - Tiling 模板编程：唯一模板参数 HAS_MASK（TilingKey 0 = 无 mask，1 = 有 mask，
//     ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL 见 fused_ssim_forward_tiling_key.h）；
//     window_size、mask 固定为 [B,1,H,W]、宽度边界均不进 TilingKey。
//   - Kernel 类型：KERNEL_TYPE_AIV_ONLY（纯 Vector），blockDim = GetCoreNumAiv()（host 侧）；
//     worker v = GetBlockIdx()，worker 数 V = GetBlockNum() × GetSubBlockNum()。
//   - 入参顺序 = IR 原型顺序 + workspace + tiling：x, y, weight, mask(OPTIONAL), score, v_mu1, v_mu2, v_s12, v_s11。
// =============================================================================

#include "kernel_operator.h"
#include "fused_ssim_forward.h"
#include "fused_ssim_forward_tiling_key.h"

template <bool HAS_MASK>
__global__ __aicore__ void fused_ssim_forward(GM_ADDR x, GM_ADDR y, GM_ADDR weight, GM_ADDR mask,
                                              GM_ADDR score, GM_ADDR v_mu1, GM_ADDR v_mu2, GM_ADDR v_s12,
                                              GM_ADDR v_s11, GM_ADDR workspace, GM_ADDR tiling)
{
    // 纯 Vector 算子，仅在 AIV 上运行；blockDim = GetCoreNumAiv()（host）。
    // 注：Tiling 模板编程（ASCENDC_TPL_*）下本宏不生效，有效 kernel 类型由
    // fused_ssim_forward_tiling_key.h 的 ASCENDC_TPL_KERNEL_TYPE_SEL 决定；此处作为全局默认声明，二者一致
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GET_TILING_DATA(tilingData, tiling);

    AscendC::TPipe pipe;
    FusedSsimForwardKernel<HAS_MASK> op;
    op.Init(x, y, weight, mask, score, v_mu1, v_mu2, v_s12, v_s11, workspace, tilingData, &pipe);
    op.Process();
}
