/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

#include "OpApiCommon.h"
#include "functions.h"

using namespace NPU_NAME_SPACE;
using namespace std;

namespace {
static const int64_t IMG_DIM = 4;
static const int64_t WEIGHT_DIM = 1;
static const int64_t WEIGHT_PADDED_LEN = 16;
static const int64_t MAX_WINDOW = 15;

#if defined(ASCEND_COMPUTE_UNI_A5)
constexpr bool kUseArch35 = true;
#else
constexpr bool kUseArch35 = false;
#endif

// 公共前置校验：全部张量 float32、同一 NPU device；weight 为 [16]；window_size 为奇数 1..15。
void CheckFusedSsimBackwardCommon(const at::Tensor &grad, const at::Tensor &img1, const at::Tensor &img2,
                                  const at::Tensor &weight, int window_size)
{
    TORCH_CHECK(grad.device().type() == at::kPrivateUse1, "fused_ssim_backward: grad must be on NPU.");
    TORCH_CHECK(img1.dim() == IMG_DIM, "fused_ssim_backward: img1 must be 4-D (B,C,H,W).");
    const at::Tensor *tensors[] = {&grad, &img1, &img2, &weight};
    const char *names[] = {"grad", "img1", "img2", "weight"};
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); ++i) {
        TORCH_CHECK(tensors[i]->device() == grad.device(), "fused_ssim_backward: ", names[i],
                    " must be on the same device as grad.");
        TORCH_CHECK(tensors[i]->scalar_type() == at::kFloat, "fused_ssim_backward: ", names[i],
                    " must be float32.");
    }
    TORCH_CHECK(weight.dim() == WEIGHT_DIM && weight.size(0) == WEIGHT_PADDED_LEN,
                "fused_ssim_backward: weight must be a [16] tensor.");
    TORCH_CHECK(window_size >= 1 && window_size <= MAX_WINDOW && (window_size % 2 == 1),
                "fused_ssim_backward: window_size must be an odd number in [1, 15].");
}

void CheckMapShapes(const at::Tensor &img1, const at::Tensor *maps[], const char *mapNames[], size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        TORCH_CHECK(maps[i]->sizes() == img1.sizes(), "fused_ssim_backward: ", mapNames[i],
                    " must have the same shape as img1.");
    }
}

void CheckFusedSsimBackwardArch35Inputs(const at::Tensor &grad, const at::Tensor &img1, const at::Tensor &img2,
                                        const at::Tensor &weight, const at::Tensor &v_mu1, const at::Tensor &v_mu2,
                                        const at::Tensor &v_s12, const at::Tensor &v_s11, int window_size)
{
    CheckFusedSsimBackwardCommon(grad, img1, img2, weight, window_size);
    TORCH_CHECK(grad.numel() == 1, "fused_ssim_backward: grad_score must be a scalar (numel == 1).");
    const at::Tensor *maps[] = {&img2, &v_mu1, &v_mu2, &v_s12, &v_s11};
    const char *mapNames[] = {"img2", "v_mu1", "v_mu2", "v_s12", "v_s11"};
    CheckMapShapes(img1, maps, mapNames, sizeof(maps) / sizeof(maps[0]));
}

void CheckFusedSsimBackwardArch22Inputs(const at::Tensor &grad, const at::Tensor &img1, const at::Tensor &img2,
                                        const at::Tensor &weight, const at::Tensor &mu1, const at::Tensor &mu2,
                                        const at::Tensor &s11, const at::Tensor &s22, const at::Tensor &s12,
                                        int window_size)
{
    CheckFusedSsimBackwardCommon(grad, img1, img2, weight, window_size);
    const at::Tensor *maps[] = {&grad, &img2, &mu1, &mu2, &s11, &s22, &s12};
    const char *mapNames[] = {"grad_ssim_map", "img2", "mu1", "mu2", "S11", "S22", "S12"};
    CheckMapShapes(img1, maps, mapNames, sizeof(maps) / sizeof(maps[0]));
}
} // namespace

// Fused SSIM backward.
// arch35: grad = scalar grad_score; v_mu1/v_mu2/v_s12/v_s11 = derivative maps saved by forward
//         (already normalized by M / D_safe); s22 is ignored (must be None).
// arch22: grad = grad_ssim_map [B,C,H,W]; the four tensor slots carry mu1, mu2, S12, S11
//         (quantity-aligned with the arch35 names), and s22 carries S22; the binding reorders
//         them to the arch22 aclnn order (mu1, mu2, S11, S22, S12) before the call.
// Always writes dx and dy; autograd discards the unused one.
std::tuple<at::Tensor, at::Tensor>
fused_ssim_backward(const at::Tensor &grad, const at::Tensor &img1, const at::Tensor &img2,
                    const at::Tensor &weight, const at::Tensor &v_mu1, const at::Tensor &v_mu2,
                    const at::Tensor &v_s12, const at::Tensor &v_s11,
                    const c10::optional<at::Tensor> &s22, int window_size)
{
    at::Tensor img1c = img1.contiguous();
    at::Tensor img2c = img2.contiguous();
    at::Tensor weightc = weight.contiguous();
    at::Tensor mu1c = v_mu1.contiguous();    // arch35: v_mu1; arch22: mu1
    at::Tensor mu2c = v_mu2.contiguous();    // arch35: v_mu2; arch22: mu2
    at::Tensor s12c = v_s12.contiguous();    // arch35: v_s12; arch22: S12
    at::Tensor s11c = v_s11.contiguous();    // arch35: v_s11; arch22: S11
    auto opts = img1c.options().dtype(at::kFloat);
    at::Tensor dx = at::empty(img1c.sizes(), opts);
    at::Tensor dy = at::empty(img1c.sizes(), opts);
    int64_t windowSizeArg = static_cast<int64_t>(window_size);

    if constexpr (kUseArch35) {
        TORCH_CHECK(!s22.has_value() || !s22->defined(),
                    "fused_ssim_backward: s22 must be None on arch35 (Ascend 950).");
        CheckFusedSsimBackwardArch35Inputs(grad, img1c, img2c, weightc, mu1c, mu2c, s12c, s11c, window_size);
        // grad_score：autograd 的 0 维 grad_out 或 [1] 均接受；aclnn 严格要求形状 [1]，在绑定层 reshape
        at::Tensor gradScoreC = grad.reshape({1}).contiguous();
        // aclnn 入参顺序：x, y, weight, v_mu1, v_mu2, v_s12, v_s11, gradScore, windowSize, dx, dy
        EXEC_NPU_CMD(aclnnFusedSsimBackward, img1c, img2c, weightc, mu1c, mu2c, s12c, s11c, gradScoreC,
                     windowSizeArg, dx, dy);
    } else {
        TORCH_CHECK(s22.has_value() && s22->defined(),
                    "fused_ssim_backward: s22 must be provided on arch22 (Atlas A2/A3).");
        at::Tensor s22c = s22->contiguous();
        at::Tensor gradMapC = grad.contiguous();
        CheckFusedSsimBackwardArch22Inputs(grad, img1c, img2c, weightc, mu1c, mu2c, s11c, s22c, s12c, window_size);
        // arch22 反向：grad_ssim_map, img1, img2, weight, mu1, mu2, S11, S22, S12, windowSize, need_grad_img2, dx, dy
        int32_t needGradImg2 = 1;
        EXEC_NPU_CMD(aclnnFusedSsimBackward, gradMapC, img1c, img2c, weightc, mu1c, mu2c, s11c, s22c, s12c,
                     windowSizeArg, needGradImg2, dx, dy);
    }
    return std::make_tuple(dx, dy);
}
