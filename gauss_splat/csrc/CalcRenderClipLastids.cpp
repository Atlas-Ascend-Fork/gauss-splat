/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/torch.h>
#include "functions.h"
#include "OpApiCommon.h"

using namespace NPU_NAME_SPACE;

namespace {
static constexpr int32_t SF_ALPHA_MAX = 1 << 2;
static constexpr int32_t SF_GRAD_ABS = 1 << 3;

void CheckTensor(const at::Tensor &tensor, const at::Tensor &gs,
                 at::ScalarType dtype, const char *name)
{
    TORCH_CHECK(tensor.device() == gs.device(), name, ": inconsistent device");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, ": unexpected dtype");
    TORCH_CHECK(tensor.is_contiguous(), name, ": expected contiguous tensor");
}
void CheckInputs(const at::Tensor &gs, const at::Tensor &coords,
                 const at::Tensor &offsets, const at::Tensor &ids)
{
    TORCH_CHECK(gs.device().type() == at::kPrivateUse1, "SIMT rendering requires NPU tensors");
    CheckTensor(gs, gs, at::kFloat, "gs");
    CheckTensor(coords, gs, at::kFloat, "tileCoords");
    CheckTensor(offsets, gs, at::kLong, "offsets");
    CheckTensor(ids, gs, at::kLong, "gsIds");
    TORCH_CHECK(gs.dim() == 2 && gs.size(1) == 10, "gs must have shape [N,10]");
    TORCH_CHECK(coords.dim() == 3 && coords.size(1) == 2, "tileCoords must have shape [T,2,P]");
    TORCH_CHECK(coords.size(2) > 0 && coords.size(2) <= 1024, "SIMT rendering requires 1 <= P <= 1024");
    TORCH_CHECK(offsets.dim() == 1 && ids.dim() == 1, "offsets and gsIds must be vectors");
}

// 可选背景色校验：存在时必须是 float32、连续、[3]（RGB），并与 gs 同设备。
void CheckBgColor(const c10::optional<at::Tensor> &bgColor, const at::Tensor &gs,
                  const char *name)
{
    const bool present = bgColor.has_value() && bgColor->defined();
    if (present) {
        const at::Tensor &bg = *bgColor;
        CheckTensor(bg, gs, at::kFloat, name);
        TORCH_CHECK(bg.dim() == 1 && bg.size(0) == 3, name, " must have shape [3]");
    }
}
}
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
calc_render_fwd_clip_last_ids(const at::Tensor &gs, const at::Tensor &tileCoords, const at::Tensor &offsets,
                              const at::Tensor &gsIds, const c10::optional<at::Tensor> &bgColor)
{
    CheckInputs(gs, tileCoords, offsets, gsIds);
    CheckBgColor(bgColor, gs, "bg_color");
    const auto t = tileCoords.size(0), p = tileCoords.size(2);
    auto color = at::zeros({3, t, p}, gs.options());
    auto depth = at::zeros({t, p}, gs.options());
    auto lastCumsum = at::zeros({t, p}, gs.options());
    auto error = at::zeros({t, p}, gs.options());
    auto lastIds = at::full({t, p}, -1, gs.options().dtype(at::kInt));
    // alpha 一等输出：alpha = 1 - T_K（float32，[T,P]，与 lastCumsum 同形）。
    auto alpha = at::zeros({t, p}, gs.options());
    EXEC_NPU_CMD(aclnnCalcRenderFwdClipLastids, gs, tileCoords, offsets, gsIds, bgColor, color, depth, lastCumsum,
                 error, lastIds, alpha);
    return std::make_tuple(color, depth, lastCumsum, error, lastIds, alpha);
}

at::Tensor
calc_render_bwd_clip_last_ids(const at::Tensor &vColor, const at::Tensor &vDepth, const at::Tensor &lastCumsum,
                              const at::Tensor &error, const at::Tensor &gs, const at::Tensor &tileCoords,
                              const at::Tensor &offsets, const at::Tensor &gsIds, const at::Tensor &lastIds,
                              const c10::optional<at::Tensor> &bgColor, const c10::optional<at::Tensor> &vAlpha,
                              const c10::optional<at::Tensor> &alphaMax, const c10::optional<at::Tensor> &gradAbs)
{
    CheckInputs(gs, tileCoords, offsets, gsIds);
    CheckTensor(vColor, gs, at::kFloat, "vColor");
    CheckTensor(vDepth, gs, at::kFloat, "vDepth");
    CheckTensor(lastCumsum, gs, at::kFloat, "lastCumsum");
    CheckTensor(error, gs, at::kFloat, "error");
    CheckTensor(lastIds, gs, at::kInt, "lastIds");
    CheckBgColor(bgColor, gs, "bg_color");
    const auto t = tileCoords.size(0), p = tileCoords.size(2);
    TORCH_CHECK(vColor.sizes() == at::IntArrayRef({3, t, p}), "vColor must have shape [3,T,P]");
    TORCH_CHECK(vDepth.sizes() == at::IntArrayRef({1, t, p}), "vDepth must have shape [1,T,P]");
    TORCH_CHECK(lastCumsum.sizes() == at::IntArrayRef({t, p}) &&
                error.sizes() == lastCumsum.sizes() && lastIds.sizes() == lastCumsum.sizes(),
                "lastCumsum, error and lastIds must have shape [T,P]");
    // vAlpha：[T,P] 或 [1,T,P]，reshape 成 [T,P]；其余形状/类型直接报错。
    c10::optional<at::Tensor> vAlphaTp;
    if (vAlpha.has_value() && vAlpha->defined()) {
        const at::Tensor &va = *vAlpha;
        CheckTensor(va, gs, at::kFloat, "vAlpha");
        TORCH_CHECK((va.dim() == 2 && va.sizes() == at::IntArrayRef({t, p})) ||
                        (va.dim() == 3 && va.sizes() == at::IntArrayRef({1, t, p})),
                    "vAlpha must have shape [T,P] or [1,T,P], got ", va.sizes());
        vAlphaTp = va.reshape({t, p}).contiguous();
    }
    const auto nGauss = gs.size(0);
    int32_t supportFeatures = 0;
    const bool calcAlphaMax = alphaMax.has_value() && alphaMax->defined();
    const bool calcGradAbs = gradAbs.has_value() && gradAbs->defined();
    if (calcAlphaMax) {
        CheckTensor(*alphaMax, gs, at::kFloat, "alphaMax");
        TORCH_CHECK(alphaMax->sizes() == at::IntArrayRef({nGauss}),
                    "alphaMax must have shape [N] (one value per gaussian), got ", alphaMax->sizes());
        supportFeatures |= SF_ALPHA_MAX;
    }
    if (calcGradAbs) {
        CheckTensor(*gradAbs, gs, at::kFloat, "gradAbs");
        TORCH_CHECK(gradAbs->sizes() == at::IntArrayRef({2, nGauss}),
                    "gradAbs must have shape [2,N] (contiguous per-gaussian layout), got ", gradAbs->sizes());
        supportFeatures |= SF_GRAD_ABS;
    }
    // Outputs stay REQUIRED: when a signal is disabled we still pass a
    // correctly-shaped scratch buffer (discarded afterwards) so the op's
    // REQUIRED-output and InferShape contracts are unchanged; the kernel skips
    // all writes for that buffer.
    at::Tensor alphaMaxOut = calcAlphaMax
        ? *alphaMax : at::empty({0}, gs.options());
    at::Tensor gradAbsOut = calcGradAbs
        ? *gradAbs : at::empty({0}, gs.options());
    auto vGs = at::zeros_like(gs);
    EXEC_NPU_CMD(aclnnCalcRenderBwdClipLastids, vColor, vDepth, lastCumsum, error, gs, tileCoords, offsets, gsIds,
                 lastIds, bgColor, vAlphaTp, supportFeatures, vGs, alphaMaxOut, gradAbsOut);
    return vGs;
}
