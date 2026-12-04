/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>

#include <mutex>
#include <string>

#include "functions.h"

std::string g_opApiSoPath;
std::once_flag init_flag; // Flag for one-time initialization

void init_op_api_so_path(const std::string& path)
{
    std::call_once(init_flag, [&]() { g_opApiSoPath = path; });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    // New Features need attribute to register here.
#ifdef ASCEND_COMPUTE_UNI_A5
    m.attr("use_arch35") = true;
    m.attr("sf_covars_fused") = true;
    m.attr("sf_render_method") = "clip_lastids";

        m.def("calc_render_fwd_clip_last_ids", &calc_render_fwd_clip_last_ids);
    m.def("calc_render_bwd_clip_last_ids", &calc_render_bwd_clip_last_ids);
    m.def("color_exposure_fwd", &color_exposure_fwd);
    m.def("color_exposure_bwd", &color_exposure_bwd);
    m.def("fused_adam_multi_lr", &fused_adam_multi_lr);

    // CBS (cube-based splatting) ops, migrated from
    // cann-recipes-spatial-intelligence. A5/arch35 only.
    m.attr("has_cbs") = true;
    m.def("projection_three_dims_gaussian_forward_cbs", &projection_three_dims_gaussian_forward_cbs);
    m.def("spherical_harmonics_forward_cbs", &spherical_harmonics_forward_cbs);
    m.def("sh_preprocess_cbs", &sh_preprocess_cbs);
    m.def("sh_preprocess_bwd_cbs", &sh_preprocess_bwd_cbs);
    m.def("gaussian_filter_cbs", &gaussian_filter_cbs);
    m.def("fully_fused_projection_bwd_cbs", &fully_fused_projection_bwd_cbs);
    m.def("cube_based_splatting_stage1", &cube_based_splatting_stage1);
    m.def("cube_based_splatting_stage2", &cube_based_splatting_stage2);
    m.def("cube_based_splatting_bwd", &cube_based_splatting_bwd);
    m.def("get_row_render_schedule", &get_row_render_schedule);
    m.def("get_batch_render_schedule", &get_batch_render_schedule);
    m.def("densify_split", &densify_split);
    m.def("weight_loss_fwd", &weight_loss_fwd);
    m.def("weight_loss_bwd", &weight_loss_bwd);
#else
    m.def("calc_render_fwd_double_clip_gsids", &calc_render_fwd_double_clip_gsids);
    m.def("calc_render_bwd_var_clip_gsids", &calc_render_bwd_var_clip_gsids);
#endif

    m.def("_init_op_api_so_path", &init_op_api_so_path);

    m.def("gaussian_sort", &gaussian_sort);

    m.def("get_render_schedule", &get_render_schedule);

    m.def("projection_three_dims_gaussian_forward", &projection_three_dims_gaussian_forward);

    m.def("quat_scales_to_covars", &quat_scales_to_covars);

    m.def("fully_fused_projection_bwd", &fully_fused_projection_bwd);

    m.def("spherical_harmonics_forward", &spherical_harmonics_forward);

    m.def("sh_preprocess_fwd", &sh_preprocess_fwd);
    m.def("sh_preprocess_bwd", &sh_preprocess_bwd);

    m.def("spherical_harmonics_bwd", &spherical_harmonics_bwd);

    m.def("flash_gaussian_build_mask", &flash_gaussian_build_mask);

    m.def("gaussian_filter", &gaussian_filter);

    m.def("fused_ssim_forward", &fused_ssim_forward);

    m.def("fused_ssim_backward", &fused_ssim_backward);
}
