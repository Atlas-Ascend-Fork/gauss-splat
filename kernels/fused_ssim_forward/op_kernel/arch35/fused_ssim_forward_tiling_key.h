/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// kernels/fused_ssim_forward/op_kernel/arch35/fused_ssim_forward_tiling_key.h
//
// TilingKey 模板参数声明：唯一模板参数 HAS_MASK（0 = 无 mask，
// 此时 M 恒为 1；1 = 有 mask，M 为净化后的广播 mask）。host 侧以
// ASCENDC_TPL_SEL_PARAM(context, hasMask) 选择 TilingKey 0 / 1；kernel 入口以
// template <bool HAS_MASK> 接收并实例化 FusedSsimForwardKernel<HAS_MASK>。
// window_size、mask 形状（固定 [B,1,H,W]）、宽度边界均不进 Key。禁止使用废弃宏 TILING_KEY_IS。
// =============================================================================

#ifndef FUSED_SSIM_FORWARD_TILING_KEY_H_
#define FUSED_SSIM_FORWARD_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

// 唯一模板参数 HAS_MASK：0 = 无 mask（M 恒为 1），1 = 有 mask（M = 净化后的广播 mask）
ASCENDC_TPL_ARGS_DECL(FusedSsimForward,
    ASCENDC_TPL_BOOL_DECL(HAS_MASK, 0, 1)
);

// 两个特化块各绑定 KERNEL_TYPE_AIV_ONLY（纯 Vector 算子，blockDim = AIV 数）；
// ASCENDC_TPL_AIV_ONLY 为 template_argument.h 中与 KernelMetaType::KERNEL_TYPE_AIV_ONLY 同值的常量（0）
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(HAS_MASK, 0), ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(HAS_MASK, 1), ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY))
);

#endif // FUSED_SSIM_FORWARD_TILING_KEY_H_
