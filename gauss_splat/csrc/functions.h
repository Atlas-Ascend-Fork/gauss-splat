/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CSRC_FUNCTIONS_H_
#define CSRC_FUNCTIONS_H_

#include <ATen/ATen.h>

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> calc_render_fwd_double_clip_gsids(const at::Tensor &gs,
    const at::Tensor &tileCoords, const at::Tensor &offsets, const at::Tensor &gsIds);

at::Tensor calc_render_bwd_var_clip_gsids(
    const at::Tensor &vColor, const at::Tensor &vDepth, const at::Tensor &lastCumsum, const at::Tensor &error,
    const at::Tensor &gs, const at::Tensor &tileCoords,
    const at::Tensor &offsets, const at::Tensor &gsIds, const at::Tensor &gsClipIndex, const at::Tensor &alphaClipIndex);

at::Tensor gaussian_sort(const at::Tensor& lb_sched, const at::Tensor& gaussian_cnt, const at::Tensor& depths,
                         const at::Tensor& gs_ids, const at::Tensor& sorted_offset, int32_t max_tile_gauss);

at::Tensor get_render_schedule(const at::Tensor& input, int num_bins);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> projection_three_dims_gaussian_forward(
    at::Tensor& means, const c10::optional<at::Tensor>& covars,
    at::Tensor& opacities, at::Tensor& viewmats, at::Tensor& ks,
    const c10::optional<at::Tensor>& quat, const c10::optional<at::Tensor>& scales,
    int32_t width, int32_t height, double eps,
    bool calc_compensations, std::string camera_model, const std::vector<at::Tensor> &outputs);

at::Tensor quat_scales_to_covars(at::Tensor& quat, at::Tensor& scales);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
fully_fused_projection_bwd(
    const at::Tensor &means, const at::Tensor &quats, const at::Tensor &scales, const at::Tensor &conics,
    const at::Tensor &viewmats, const at::Tensor &Ks, const at::Tensor &v_means2d, const at::Tensor &v_depths,
    const at::Tensor &v_conics, const at::Tensor &v_colors_culling, const at::Tensor &v_opacities_culling,
    const at::Tensor &filter, const c10::optional<at::Tensor> &compensations,
    const c10::optional<at::Tensor> &v_vi_culling, const c10::optional<at::Tensor> &opacities,
    const c10::optional<at::Tensor> &vi, const c10::optional<at::Tensor> &sigma,
    const c10::optional<at::Tensor> &depths, const c10::optional<at::Tensor> &dense_indices, const c10::optional<at::Tensor> &cnt,
    int width, int height, int32_t max_compact_count, int32_t support_features, const std::vector<at::Tensor> &outputs);

at::Tensor spherical_harmonics_forward(at::Tensor& dirs, at::Tensor& coeffs, int32_t degrees_to_use);

at::Tensor sh_preprocess_fwd(const at::Tensor& camtoworlds, const at::Tensor& means);
at::Tensor sh_preprocess_bwd(const at::Tensor& means, const at::Tensor& camtoworlds,
                             const at::Tensor& rays_d, const at::Tensor& v_rays_d);

std::tuple<at::Tensor, at::Tensor> spherical_harmonics_bwd(at::Tensor &dirs, at::Tensor &coeffs,
                                                           at::Tensor &v_colors, int degree);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> flash_gaussian_build_mask(
    at::Tensor& means2d, at::Tensor& opacity, at::Tensor& conics, at::Tensor& covars2d, at::Tensor& depths,
    at::Tensor& cnt, at::Tensor& tile_grid, double image_width, double image_height, int32_t tile_size, double bbox_mult);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
gaussian_filter(at::Tensor &means, at::Tensor &colors, at::Tensor &det, at::Tensor &opacities, at::Tensor &means2d,
                at::Tensor &depths, at::Tensor &radius, at::Tensor &conics, at::Tensor &covars2d,
                const c10::optional<at::Tensor> &compensations, const c10::optional<at::Tensor> &quat,
                const c10::optional<at::Tensor> &scales, const c10::optional<at::Tensor> &vi,
                const c10::optional<at::Tensor> &sigma, int width, int height, double near_plane, double far_plane, int support_features, const std::vector<at::Tensor> &outputs);

// SIMT rendering: lastIds contains per-pixel global positions in gsIds.
// Optional bgColor enables background blending when present; backward receives
// the same background value used by the forward pass (not dL/dbg).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
calc_render_fwd_clip_last_ids(const at::Tensor &gs, const at::Tensor &tileCoords, const at::Tensor &offsets,
                              const at::Tensor &gsIds, const c10::optional<at::Tensor> &bgColor);
at::Tensor
calc_render_bwd_clip_last_ids(const at::Tensor &vColor, const at::Tensor &vDepth, const at::Tensor &lastCumsum,
                              const at::Tensor &error, const at::Tensor &gs, const at::Tensor &tileCoords,
                              const at::Tensor &offsets, const at::Tensor &gsIds, const at::Tensor &lastIds,
                              const c10::optional<at::Tensor> &bgColor, const c10::optional<at::Tensor> &vAlpha,
                              const c10::optional<at::Tensor> &alphaMax, const c10::optional<at::Tensor> &gradAbs);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
fused_ssim_forward(at::Tensor &img1, at::Tensor &img2, at::Tensor &weight, int window_size);

std::tuple<at::Tensor, at::Tensor>
fused_ssim_backward(at::Tensor &grad_ssim_map, at::Tensor &img1, at::Tensor &img2, at::Tensor &weight,
                    at::Tensor &mu1, at::Tensor &mu2, at::Tensor &s11, at::Tensor &s22, at::Tensor &s12,
                    int window_size, int need_grad_img2);

std::tuple<at::Tensor, at::Tensor, at::Tensor> color_exposure_fwd(
    at::Tensor& colors, at::Tensor& means2d, at::Tensor& exposure, at::Tensor& cnt,
    int32_t width, int32_t height, int32_t clamp);

std::tuple<at::Tensor, at::Tensor> color_exposure_bwd(
    at::Tensor& colors, at::Tensor& vColorsIn, at::Tensor& exposure, at::Tensor& cnt,
    const c10::optional<at::Tensor> &gridIndex, const c10::optional<at::Tensor>& gridWeight,
    int32_t clamp, int32_t calcExpGrad);

void fused_adam_multi_lr(std::vector<at::Tensor>& params, std::vector<at::Tensor>& grads,
           std::vector<at::Tensor>& exp_avgs, std::vector<at::Tensor>& exp_avg_sqs,
           std::vector<double>& lrs, double beta1, double beta2, double eps, double weight_decay, int64_t step);

// ==== CBS (cube-based splatting) APIs ====
// Migrated from cann-recipes-spatial-intelligence. Callables that collide with
// 3dgs baseline signatures carry a `_cbs` suffix; their aclnn backends are the
// renamed `*_cbs` kernel ops (A5/arch35 only).

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> projection_three_dims_gaussian_forward_cbs(
    at::Tensor& means, at::Tensor& covars, at::Tensor& opacities,
    at::Tensor& viewmats, at::Tensor& ks,
    at::Tensor& quat, at::Tensor& scales,
    int32_t width, int32_t height, double eps,
    bool calc_compensations, std::string camera_model, bool is_arch35,
    at::Tensor& means2d, at::Tensor& depths, at::Tensor& conics,
    at::Tensor& compensations, at::Tensor& det, at::Tensor& radius, at::Tensor& covars2d);

at::Tensor spherical_harmonics_forward_cbs(at::Tensor& dirs, at::Tensor& coeffs, int32_t degrees_to_use, at::Tensor& output);

at::Tensor sh_preprocess_cbs(const at::Tensor& camtoworlds, const at::Tensor& means, at::Tensor& rays_d);

std::tuple<at::Tensor, at::Tensor> sh_preprocess_bwd_cbs(
    const at::Tensor& means, const at::Tensor& camtoworlds, const at::Tensor& rays_d,
    const at::Tensor& v_rays_d, int32_t sh_degree, at::Tensor& v_means,
    at::Tensor& v_camtoworlds);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
gaussian_filter_cbs(const at::Tensor &means, const at::Tensor &colors, const at::Tensor &quats, const at::Tensor &scales, const at::Tensor &det, const at::Tensor &depths, const at::Tensor &means2d,
                const at::Tensor &radius, const at::Tensor &conics, const at::Tensor &covars2d, const at::Tensor &opacities,
                const c10::optional<at::Tensor> &compensations, const at::Tensor &vi, const at::Tensor &sigma,
                float width, float height, float near_plane,
                float far_plane, float if_depth_correct,
                at::Tensor &means_culling, at::Tensor &colors_culling, at::Tensor &quats_culling,
                at::Tensor &scales_culling, at::Tensor &means2d_culling, at::Tensor &depths_culling,
                at::Tensor &radius_culling, at::Tensor &covars2d_culling, at::Tensor &conics_culling,
                at::Tensor &opacities_culling, at::Tensor &vi_culling, at::Tensor &compensations_culling,
                at::Tensor &filter_float, at::Tensor &cnt_float, at::Tensor &dense_indices, at::Tensor &proj_filter_packed);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> fully_fused_projection_bwd_cbs(
    const at::Tensor &means, const at::Tensor &quats, const at::Tensor &scales, const at::Tensor &conics,
    const at::Tensor &viewmats, const at::Tensor &Ks,
    const at::Tensor &v_means2d_culling, const at::Tensor &v_depths_culling,
    const at::Tensor &v_conics_culling, const at::Tensor &v_colors_culling,
    const at::Tensor &v_opacities_culling, const at::Tensor &v_vi_culling, const at::Tensor &opacities_in_culling,
    const at::Tensor &vi_culling, const at::Tensor &sigma_culling,
    const at::Tensor &depths_culling, const at::Tensor &compensations_or_ones,
    const at::Tensor &dense_indices, const at::Tensor &cnt_flat,
    int32_t dense_g, int32_t slice_count, int32_t batch_count, int32_t camera_count,
    int32_t max_compact_count, int32_t chunk_stride, int32_t total_tasks, int32_t scalar_one,
    int32_t feature2, int32_t feature3, int32_t feature4, int32_t view_cols, int32_t k_cols,
    int32_t if_depth_correct, int32_t image_width, int32_t image_height, int32_t color_dims,
    at::Tensor &v_pW, at::Tensor &v_quats, at::Tensor &v_scales, at::Tensor &v_colors, at::Tensor &v_opacities,
    at::Tensor &dL_dvi, at::Tensor &dL_dsigma, at::Tensor &v_viewmats,
    at::Tensor &v_ks);

std::tuple<at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_stage1(at::Tensor& means2d, at::Tensor& opacity, at::Tensor& conics,
                                                         at::Tensor& covars2d, at::Tensor& cnt, at::Tensor& tile_grid, at::Tensor& colors, at::Tensor& depths, at::Tensor& gather_result, at::Tensor& tiles_per_gauss, at::Tensor& gather_valid_guass, at::Tensor& tiles_per_gauss_cumsum, int32_t image_width, int32_t image_height, int32_t tile_size, int32_t block_dim, bool use_polynomial, bool use_tighter_culling, bool use_tightest_culling);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_stage2(at::Tensor& means2d, at::Tensor& opacity, at::Tensor& vi, at::Tensor& conics,
                                                                            at::Tensor& colors, at::Tensor& depths,
                                                                            at::Tensor& sort_gather_tilekey_depth,
                                                                            at::Tensor& unsort_gather_gauss_idx,
                                                                            at::Tensor& sort_indices,
                                                                            at::Tensor& lb_sched,
                                                                            at::Tensor& tile_grid,
                                                                            at::Tensor& tile_gs_num,
                                                                            at::Tensor& tile_gs_start_pos,
                                                                            at::Tensor& bg_color,
                                                                            int32_t batch_size, int32_t camera_num,
                                                                            int32_t gauss_num, int32_t num_tile,
                                                                            int32_t tile_size, int32_t block_dim, float weight_background);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_bwd(at::Tensor& d_color_norm, at::Tensor& render_color,
                     at::Tensor& gs_duplicated_features, at::Tensor& gs_duplicated_rgbd, at::Tensor& tile_gs_num, at::Tensor& tile_gs_start_pos, at::Tensor& sort_gather_gauss_idx, at::Tensor& sort_gather_tilekey_depth,
                     at::Tensor& lb_sched, at::Tensor& v_weight, at::Tensor& bg_color, at::Tensor& opacity, at::Tensor& vi, int32_t tile_size, int32_t render_channel_num, int32_t use_weight_loss, int32_t block_dim, int32_t gaussian_num, float weight_background, int32_t accuracy_backward,
                     at::Tensor& d_gs, at::Tensor& d_opacity, at::Tensor& d_vi, at::Tensor& alpha_max_out, at::Tensor& grad_abs_out);

at::Tensor get_row_render_schedule(const at::Tensor &nums_tensor, int num_cores, int tiles_per_row);

at::Tensor get_batch_render_schedule(const at::Tensor &nums_tensor, int num_bins);

std::tuple<
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor>
densify_split(
    at::Tensor& means,
    at::Tensor& quats,
    at::Tensor& raw_scales,
    at::Tensor& raw_opacity,

    at::Tensor& scales,
    at::Tensor& opacity,

    at::Tensor& dc,
    at::Tensor& sh,
    at::Tensor& features_do,
    at::Tensor& ro,

    at::Tensor& clone_mask,
    at::Tensor& split_mask,
    at::Tensor& noise,

    int32_t clones,
    int32_t splits,
    int32_t long_axis,
    int32_t edc
);

std::tuple<at::Tensor, at::Tensor, at::Tensor> weight_loss_fwd(
    at::Tensor& depth,
    at::Tensor& weight,
    at::Tensor& image_loss,
    at::Tensor& ssim_loss);

at::Tensor weight_loss_bwd(
    at::Tensor& signs,
    at::Tensor& metadata,
    at::Tensor& grad_loss);

#endif // CSRC_FUNCTIONS_H_
