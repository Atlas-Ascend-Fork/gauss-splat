#pragma once

__simt_vf__ __launch_bounds__(256) inline void _simt_accumulate_projection_outputs(__ubuf__ int* dense_indices_ub, __ubuf__ float* color0_ub, __ubuf__ float* color1_ub, __ubuf__ float* color2_ub, __ubuf__ float* color3_ub, __ubuf__ float* color4_ub, __ubuf__ float* color5_ub, __ubuf__ float* color6_ub, __ubuf__ float* vpw0_ub, __ubuf__ float* vpw1_ub, __ubuf__ float* vpw2_ub, __ubuf__ float* opacity_ub, __ubuf__ float* vvi_ub, __ubuf__ float* vi_in_ub, __ubuf__ float* depths_ub, __ubuf__ float* sigma_ub, __ubuf__ float* quat0_ub, __ubuf__ float* quat1_ub, __ubuf__ float* quat2_ub, __ubuf__ float* quat3_ub, __ubuf__ float* scale0_ub, __ubuf__ float* scale1_ub, __ubuf__ float* scale2_ub, __gm__ float* v_colors_gm, __gm__ float* v_p_w_gm, __gm__ float* v_opacities_gm, __gm__ float* dvi_gm, __gm__ float* dsigma_gm, __gm__ float* v_quats_gm, __gm__ float* v_scales_gm, int base1, int slice_base1, int color_base, int color_base_ch1, int color_base_ch2, int color_base_ch3, int color_base_ch4, int color_base_ch5, int color_base_ch6, int base3, int base3_ch1, int base3_ch2, int base4, int base4_ch1, int base4_ch2, int base4_ch3, int valid_cols, int color_dims, int if_depth_correct){
    float thread_dsigma = 0.0f;
    for (int lane = Simt::GetThreadIdx<0>(); lane < valid_cols; lane += Simt::GetThreadNum<0>()) {
        int dense_gidx = dense_indices_ub[lane];
        Simt::AtomicAdd(v_colors_gm + (color_base + dense_gidx), color0_ub[lane]);
        Simt::AtomicAdd(v_colors_gm + (color_base_ch1 + dense_gidx), color1_ub[lane]);
        Simt::AtomicAdd(v_colors_gm + (color_base_ch2 + dense_gidx), color2_ub[lane]);
        if (color_dims > 3) {
            Simt::AtomicAdd(v_colors_gm + (color_base_ch3 + dense_gidx), color3_ub[lane]);
        }
        if (color_dims > 4) {
            Simt::AtomicAdd(v_colors_gm + (color_base_ch4 + dense_gidx), color4_ub[lane]);
        }
        if (color_dims > 5) {
            Simt::AtomicAdd(v_colors_gm + (color_base_ch5 + dense_gidx), color5_ub[lane]);
        }
        if (color_dims > 6) {
            Simt::AtomicAdd(v_colors_gm + (color_base_ch6 + dense_gidx), color6_ub[lane]);
        }
        Simt::AtomicAdd(v_p_w_gm + (base3 + dense_gidx), vpw0_ub[lane]);
        Simt::AtomicAdd(v_p_w_gm + (base3_ch1 + dense_gidx), vpw1_ub[lane]);
        Simt::AtomicAdd(v_p_w_gm + (base3_ch2 + dense_gidx), vpw2_ub[lane]);
        Simt::AtomicAdd(v_opacities_gm + (base1 + dense_gidx), opacity_ub[lane]);
        float vvi = vvi_ub[lane];
        if (if_depth_correct > 0) {
            float sigma_value = sigma_ub[0];
            float inv_sigma = 1.0f / sigma_value;
            float depth = depths_ub[lane];
            float depth_correct = 1.0f - depth * inv_sigma;
            if (depth_correct < 0.0f) {
                depth_correct = 0.0f;
            }
            float depth_correct_safe = depth_correct;
            if (depth_correct_safe < 1e-09f) {
                depth_correct_safe = 1e-09f;
            }
            float vi_raw = vi_in_ub[lane] / depth_correct_safe;
            Simt::AtomicAdd(dvi_gm + (slice_base1 + dense_gidx), vvi * depth_correct);
            thread_dsigma = thread_dsigma + (((vvi * vi_raw) * depth) * inv_sigma) * inv_sigma;
        } else {
            Simt::AtomicAdd(dvi_gm + (slice_base1 + dense_gidx), vvi);
        }
        Simt::AtomicAdd(v_quats_gm + (base4 + dense_gidx), quat0_ub[lane]);
        Simt::AtomicAdd(v_quats_gm + (base4_ch1 + dense_gidx), quat1_ub[lane]);
        Simt::AtomicAdd(v_quats_gm + (base4_ch2 + dense_gidx), quat2_ub[lane]);
        Simt::AtomicAdd(v_quats_gm + (base4_ch3 + dense_gidx), quat3_ub[lane]);
        Simt::AtomicAdd(v_scales_gm + (base3 + dense_gidx), scale0_ub[lane]);
        Simt::AtomicAdd(v_scales_gm + (base3_ch1 + dense_gidx), scale1_ub[lane]);
        Simt::AtomicAdd(v_scales_gm + (base3_ch2 + dense_gidx), scale2_ub[lane]);
    }
    if (if_depth_correct > 0) {
        float warp_dsigma = Simt::WarpReduceAddSync(thread_dsigma);
        if ((Simt::GetThreadIdx<0>() % 32) == 0) {
            if (warp_dsigma != 0.0f) {
                Simt::AtomicAdd(dsigma_gm + (0), warp_dsigma);
            }
        }
    }
}
