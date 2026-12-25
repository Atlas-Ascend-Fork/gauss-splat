/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

#include <vector>
#include "OpApiCommon.h"
#include "functions.h"

using namespace NPU_NAME_SPACE;
using namespace std;

namespace {
static const int64_t IMG_DIM = 4;
static const int64_t WEIGHT_DIM = 1;
static const int64_t WEIGHT_PADDED_LEN = 16;
static const int64_t MAX_WINDOW = 15;
static const int64_t MAX_NUMEL = 2147483647;    // int32 设备寻址上限 2^31 − 1

// arch35 (Ascend 950): new scalar interface (score + v_mu1/v_mu2/v_s12/v_s11, optional mask;
//                      derivative maps already include the M / D_safe normalization, where
//                      D = sum(M) and D_safe = D > 0 ? D : 1);
// arch22 (A2/A3): split ssim_map / window moments interface without mask.
#if defined(ASCEND_COMPUTE_UNI_A5)
constexpr bool kUseArch35 = true;
#else
constexpr bool kUseArch35 = false;
#endif

// 调用 aclnn 前的 TORCH_CHECK 前置校验：
// 全部张量 float32、同一 NPU device；weight 为 [16]；window_size 为奇数 1..15；
// arch35 下 mask 为空或形状为 [B,1,H,W]（B / H / W 与 x 一致），arch22 不支持 mask。
void CheckFusedSsimForwardInputs(const at::Tensor &img1, const at::Tensor &img2, const at::Tensor &weight,
                                 const c10::optional<at::Tensor> &mask, int window_size)
{
    TORCH_CHECK(img1.device().type() == at::kPrivateUse1, "fused_ssim_forward: img1 must be on NPU.");
    TORCH_CHECK(img2.device() == img1.device(), "fused_ssim_forward: img2 must be on the same device as img1.");
    TORCH_CHECK(weight.device() == img1.device(), "fused_ssim_forward: weight must be on the same device as img1.");
    TORCH_CHECK(img1.dim() == IMG_DIM, "fused_ssim_forward: img1 must be 4-D (B,C,H,W).");
    TORCH_CHECK(img2.dim() == IMG_DIM, "fused_ssim_forward: img2 must be 4-D (B,C,H,W).");
    TORCH_CHECK(img1.sizes() == img2.sizes(), "fused_ssim_forward: img1 and img2 must have the same shape.");
    for (int64_t d = 0; d < IMG_DIM; ++d) {
        TORCH_CHECK(img1.size(d) >= 1, "fused_ssim_forward: empty tensor is not supported (B/C/H/W must be >= 1).");
    }
    TORCH_CHECK(img1.numel() <= MAX_NUMEL, "fused_ssim_forward: img1.numel() must not exceed 2^31 - 1.");
    TORCH_CHECK(weight.dim() == WEIGHT_DIM && weight.size(0) == WEIGHT_PADDED_LEN,
                "fused_ssim_forward: weight must be a [16] tensor (1-D Gaussian window zero-padded to 16).");
    TORCH_CHECK(window_size >= 1 && window_size <= MAX_WINDOW && (window_size % 2 == 1),
                "fused_ssim_forward: window_size must be an odd number in [1, 15].");
    TORCH_CHECK(img1.scalar_type() == at::kFloat, "fused_ssim_forward: img1 must be float32.");
    TORCH_CHECK(img2.scalar_type() == at::kFloat, "fused_ssim_forward: img2 must be float32.");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "fused_ssim_forward: weight must be float32.");

    if (mask.has_value() && mask->defined()) {
        TORCH_CHECK(kUseArch35, "fused_ssim_forward: mask is not supported on arch22 (Atlas A2/A3).");
        const at::Tensor &m = *mask;
        TORCH_CHECK(m.device() == img1.device(), "fused_ssim_forward: mask must be on the same device as img1.");
        TORCH_CHECK(m.scalar_type() == at::kFloat, "fused_ssim_forward: mask must be float32.");
        TORCH_CHECK(m.dim() == 4 && m.size(0) == img1.size(0) && m.size(1) == 1 &&
                        m.size(2) == img1.size(2) && m.size(3) == img1.size(3),
                    "fused_ssim_forward: mask must have shape [B,1,H,W] matching img1.");
        TORCH_CHECK(m.numel() >= 1, "fused_ssim_forward: empty mask is not supported.");
    }
}
} // namespace

// Fused SSIM forward.
// arch35: returns (score[1], v_mu1, v_mu2, v_s12, v_s11) -- derivative maps saved for backward:
//         v_mu1 = ds/dmu1 (mu1 = G(x)), v_mu2 = ds/dmu2 (mu2 = G(y)),
//         v_s12 = ds/ds12 (s12 = G(x*y)), v_s11 = ds/ds11 (s11 = G(x^2); same as s22 = G(y^2),
//         implementation carries the common factor 2, i.e. 2*ds/ds11 = 2*ds/ds22);
//         all four already include the M / D_safe normalization (D = sum(M), D_safe = D > 0 ? D : 1;
//         without mask M = 1, D_safe = N = B*C*H*W);
// arch22: returns (ssim_map, mu1, mu2, S11, S22, S12) -- the legacy arch22 operator outputs.
// img1 / img2: [B,C,H,W] float32; weight: [16] 1-D Gaussian window (first window_size taps valid);
// mask (arch35 only): optional [B,1,H,W] weight (made contiguous here);
// window_size: odd in [1, 15].
std::vector<at::Tensor> fused_ssim_forward(const at::Tensor &img1, const at::Tensor &img2,
                                           const at::Tensor &weight, const c10::optional<at::Tensor> &mask,
                                           int window_size)
{
    // 非连续输入先转连续，再校验、再调用 aclnn
    at::Tensor img1c = img1.contiguous();
    at::Tensor img2c = img2.contiguous();
    at::Tensor weightc = weight.contiguous();
    at::Tensor maskc;
    if (mask.has_value() && mask->defined()) {
        maskc = mask->contiguous();
    }
    c10::optional<at::Tensor> maskOpt;
    if (maskc.defined()) {
        maskOpt = maskc;
    }
    CheckFusedSsimForwardInputs(img1c, img2c, weightc, maskOpt, window_size);

    auto opts = img1c.options().dtype(at::kFloat);
    if constexpr (kUseArch35) {
        at::Tensor score = at::empty({1}, opts);
        at::Tensor vMu1  = at::empty(img1c.sizes(), opts);
        at::Tensor vMu2  = at::empty(img1c.sizes(), opts);
        at::Tensor vS12  = at::empty(img1c.sizes(), opts);
        at::Tensor vS11  = at::empty(img1c.sizes(), opts);
        // aclnn 属性 windowSize 为 int64_t：以 int64_t 左值传入（EXEC_NPU_CMD 的参数须为左值）
        int64_t windowSizeArg = static_cast<int64_t>(window_size);
        EXEC_NPU_CMD(aclnnFusedSsimForward, img1c, img2c, weightc, maskOpt, windowSizeArg, score,
                     vMu1, vMu2, vS12, vS11);
        return std::vector<at::Tensor>{score, vMu1, vMu2, vS12, vS11};
    } else {
        at::Tensor ssimMap = at::empty(img1c.sizes(), opts);
        at::Tensor mu1     = at::empty(img1c.sizes(), opts);
        at::Tensor mu2     = at::empty(img1c.sizes(), opts);
        at::Tensor s11     = at::empty(img1c.sizes(), opts);
        at::Tensor s22     = at::empty(img1c.sizes(), opts);
        at::Tensor s12     = at::empty(img1c.sizes(), opts);
        int64_t windowSizeArg = static_cast<int64_t>(window_size);
        EXEC_NPU_CMD(aclnnFusedSsimForward, img1c, img2c, weightc, windowSizeArg, ssimMap, mu1, mu2, s11, s22, s12);
        return std::vector<at::Tensor>{ssimMap, mu1, mu2, s11, s22, s12};
    }
}
