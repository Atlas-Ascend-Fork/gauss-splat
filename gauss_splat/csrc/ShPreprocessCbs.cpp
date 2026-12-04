/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "functions.h"
#include "OpApiCommon.h"

using namespace NPU_NAME_SPACE;

namespace {
void check_tensor(const at::Tensor& t, const at::Tensor& reference, const char* name)
{
    TORCH_CHECK(t.device() == reference.device() && t.scalar_type() == at::kFloat,
                name, " must be float32 on the same NPU as means");
}

void check_inputs(const at::Tensor& cameras, const at::Tensor& means, const at::Tensor& rays)
{
    TORCH_CHECK(torch_npu::utils::is_npu(means), "means must be an NPU tensor");
    check_tensor(means, means, "means");
    check_tensor(cameras, means, "camtoworlds");
    check_tensor(rays, means, "rays_d");
    TORCH_CHECK(means.dim() == 2 && means.size(0) == 3, "expected means [3, N]");
    TORCH_CHECK(cameras.dim() == 3 && cameras.size(0) >= 1 &&
                cameras.size(1) == 4 && cameras.size(2) == 4, "expected camtoworlds [C, 4, 4]");
    TORCH_CHECK(rays.sizes() == at::IntArrayRef({1, 3, means.size(1)}), "expected rays_d [1, 3, N]");
}
} // namespace

at::Tensor sh_preprocess_cbs(const at::Tensor& camtoworlds, const at::Tensor& means,
                         at::Tensor& rays_d)
{
    check_inputs(camtoworlds, means, rays_d);
    TORCH_CHECK(rays_d.is_contiguous(), "rays_d output must be contiguous");
    if (means.numel() != 0) {
        auto cameras = camtoworlds.contiguous();
        auto positions = means.contiguous();
        EXEC_NPU_CMD(aclnnShPreprocess, cameras, positions, rays_d);
    }
    return rays_d;
}

std::tuple<at::Tensor, at::Tensor> sh_preprocess_bwd_cbs(
    const at::Tensor& means, const at::Tensor& camtoworlds, const at::Tensor& rays_d,
    const at::Tensor& v_rays_d, int32_t sh_degree, at::Tensor& v_means, at::Tensor& v_camtoworlds)
{
    check_inputs(camtoworlds, means, rays_d);
    check_tensor(v_rays_d, means, "v_rays_d");
    check_tensor(v_means, means, "v_means");
    check_tensor(v_camtoworlds, means, "v_camtoworlds");
    TORCH_CHECK(v_rays_d.sizes() == rays_d.sizes(), "v_rays_d shape mismatch");
    TORCH_CHECK(v_means.sizes() == means.sizes() && v_means.is_contiguous(),
                "v_means must be contiguous with the same shape as means");
    TORCH_CHECK(v_camtoworlds.sizes() == camtoworlds.sizes() && v_camtoworlds.is_contiguous(),
                "v_camtoworlds must be contiguous with the same shape as camtoworlds");

    // Each NPU core adds its partial camera gradient to the same output.
    v_camtoworlds.zero_();
    if (means.numel() != 0) {
        auto positions = means.contiguous();
        auto cameras = camtoworlds.contiguous();
        auto rays = rays_d.contiguous();
        auto ray_grad = v_rays_d.contiguous();
        int64_t degree = sh_degree;
        EXEC_NPU_CMD(aclnnShPreprocessBwdCbs, positions, cameras, rays, ray_grad, degree,
                     v_means, v_camtoworlds);
    }
    return std::make_tuple(v_means, v_camtoworlds);
}
