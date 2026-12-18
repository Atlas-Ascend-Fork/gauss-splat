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
#include <vector>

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

// quat -> 3x3 rotation matrix (A5/arch35 only): quat (B, 4, N) wxyz -> rotmat (B, 3, 3, N);
// bwd is its VJP: quat (B, 4, N) + v_rotmat (B, 3, 3, N) -> v_quat (B, 4, N).
at::Tensor quat_to_rotmat_fwd(const at::Tensor& quat);
at::Tensor quat_to_rotmat_bwd(const at::Tensor& quat, const at::Tensor& v_rotmat);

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

// Fused SSIM forward. arch35: (score[1], v_mu1, v_mu2, v_s12, v_s11) where the four derivative maps
// saved for backward are: v_mu1 = ds/dmu1 (mu1 = G(x)), v_mu2 = ds/dmu2 (mu2 = G(y)),
// v_s12 = ds/ds12 (s12 = G(x*y)), v_s11 = ds/ds11 (s11 = G(x^2); same as s22 = G(y^2),
// implementation carries the common factor 2); all four already include the M / D_safe
// normalization (D = sum(M), D_safe = D > 0 ? D : 1; without mask M = 1, D_safe = N = B*C*H*W);
// arch22 (mask unsupported): (ssim_map, mu1, mu2, S11, S22, S12).
// img1/img2: [B,C,H,W] float32; weight: [16] 1-D Gaussian window;
// mask: optional [B,1,H,W]; window_size: odd in [1,15].
std::vector<at::Tensor> fused_ssim_forward(const at::Tensor &img1, const at::Tensor &img2,
                                           const at::Tensor &weight, const c10::optional<at::Tensor> &mask,
                                           int window_size);

// Fused SSIM backward. arch35: grad = scalar grad_score (numel == 1), v_mu1/v_mu2/v_s12/v_s11 =
// derivative maps saved by forward, already normalized by M / D_safe (D = sum(M),
// D_safe = D > 0 ? D : 1), s22 = None. arch22: grad = grad_ssim_map [B,C,H,W], the four tensor
// slots carry mu1, mu2, S12, S11 and s22 carries S22. Returns (dx, dy).
std::tuple<at::Tensor, at::Tensor>
fused_ssim_backward(const at::Tensor &grad, const at::Tensor &img1, const at::Tensor &img2,
                    const at::Tensor &weight, const at::Tensor &v_mu1, const at::Tensor &v_mu2,
                    const at::Tensor &v_s12, const at::Tensor &v_s11,
                    const c10::optional<at::Tensor> &s22, int window_size);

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
// Migrated from cann-recipes-spatial-intelligence (A5/arch35 only). Shared
// building blocks (gaussian_filter, projection, spherical harmonics,
// sh_preprocess) reuse the 3dgs wrappers above.

std::tuple<at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_stage1(at::Tensor& means2d, at::Tensor& opacity, at::Tensor& conics,
                                                         at::Tensor& covars2d, at::Tensor& cnt, at::Tensor& tile_grid, at::Tensor& colors, at::Tensor& depths, at::Tensor& gather_result, at::Tensor& tiles_per_gauss, at::Tensor& gather_valid_guass, at::Tensor& tiles_per_gauss_cumsum, int32_t image_width, int32_t image_height, int32_t tile_size, int32_t block_dim, bool use_polynomial, bool use_tighter_culling, bool use_tightest_culling);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_stage2(at::Tensor& means2d, at::Tensor& opacity, at::Tensor& vi, at::Tensor& conics,
                                                                            at::Tensor& colors, at::Tensor& depths,
                                                                            at::Tensor& sort_gather_tilekey_depth,
                                                                            at::Tensor& unsort_gather_gauss_idx,
                                                                            at::Tensor& sort_indices,
                                                                            at::Tensor& lb_sched,
                                                                            at::Tensor& tile_grid,
                                                                            at::Tensor& tile_gs_num,
                                                                            at::Tensor& tile_gs_start_pos,
                                                                            at::Tensor& bg_color,
                                                                            at::Tensor& weight_background,
                                                                            int32_t batch_size, int32_t camera_num,
                                                                            int32_t gauss_num, int32_t num_tile,
                                                                            int32_t tile_size, int32_t block_dim);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_bwd(at::Tensor& d_color_norm, at::Tensor& render_color,
                     at::Tensor& gs_duplicated_features, at::Tensor& gs_duplicated_rgbd, at::Tensor& tile_gs_num, at::Tensor& tile_gs_start_pos, at::Tensor& sort_gather_gauss_idx, at::Tensor& sort_gather_tilekey_depth,
                     at::Tensor& lb_sched, at::Tensor& v_weight, at::Tensor& bg_color, at::Tensor& weight_background, at::Tensor& opacity, at::Tensor& vi, const c10::optional<at::Tensor>& v_alpha, int32_t tile_size, int32_t render_channel_num, int32_t use_weight_loss, int32_t block_dim, int32_t gaussian_num, int32_t accuracy_backward,
                     at::Tensor& d_gs, at::Tensor& d_opacity, at::Tensor& d_vi, at::Tensor& alpha_max_out, at::Tensor& grad_abs_out);

at::Tensor get_row_render_schedule(const at::Tensor &nums_tensor, int num_cores, int tiles_per_row);

at::Tensor get_batch_render_schedule(const at::Tensor &nums_tensor, int num_bins);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
densify_split(at::Tensor &means, at::Tensor &quats, at::Tensor &raw_scales, at::Tensor &raw_opacity,
    at::Tensor &scales, at::Tensor &opacity, at::Tensor &dc, at::Tensor &sh, at::Tensor &features_do,
    at::Tensor &ro, at::Tensor &clone_mask, at::Tensor &split_mask, at::Tensor &noise, int64_t clones,
    int64_t splits, int64_t long_axis, int64_t edc);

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
