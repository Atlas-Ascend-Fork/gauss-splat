#pragma once

// dL/d(weight_background)：denom = wg + wb，且 render_c = (unnorm_c + wb*bg_c)/denom、
// alpha = (denom - wb)/denom，因此
//   dL/dwb = sum_p [ sum_c v_color[c] * drender_c/dwb + v_weight + v_alpha * dalpha/dwb ]
// 其中 drender_c/dwb = (bg_c - render_c)/denom（rgb）/ -render_c/denom（其余通道），
// dalpha/dwb = -(denom - wb)/denom^2。空 tile 的三个输出都与 wb 无关，直接跳过。
__simt_vf__ __launch_bounds__(1024) inline void accumulate_d_weight_background_simt(__gm__ float* d_color_norm, __gm__ float* render_color, __gm__ float* v_weight, __gm__ float* v_alpha, __gm__ int* tile_gs_num, __gm__ float* bg_color, __gm__ float* d_weight_background, float weight_background, int vec_idx, int vec_num, int batch_size, int camera_num, int num_tile, int cal_pixel, int render_channel_num, int use_weight_loss, int use_alpha_grad){
    int stride = Simt::GetThreadNum<0>() * vec_num;
    int total_pixel = batch_size * camera_num * num_tile * cal_pixel;
    int unnorm_channel_stride = render_channel_num + 1;
    float eps = 0.0001f;
    float sum = 0.0f;
    for (int flat_idx = Simt::GetThreadIdx<0>() + vec_idx * Simt::GetThreadNum<0>(); flat_idx < total_pixel; flat_idx += stride) {
        int pixel_idx = flat_idx % cal_pixel;
        int tile_linear = flat_idx / cal_pixel;
        if (tile_gs_num[tile_linear] == 0) {
            continue;
        }
        int unnorm_base = tile_linear * unnorm_channel_stride * cal_pixel + pixel_idx;
        int d_color_base = tile_linear * render_channel_num * cal_pixel + pixel_idx;
        float denom = render_color[unnorm_base + render_channel_num * cal_pixel] + weight_background;
        if (!(denom > eps)) {
            denom = eps;
        }
        float denom_inv = 1.0f / denom;
        for (int cidx = 0; cidx < render_channel_num; cidx++) {
            float unnorm_c = render_color[unnorm_base + cidx * cal_pixel];
            float v_color_c = d_color_norm[d_color_base + cidx * cal_pixel];
            float d_render_d_wb;
            if (cidx < 3) {
                float render_c = (unnorm_c + weight_background * bg_color[cidx]) * denom_inv;
                d_render_d_wb = (bg_color[cidx] - render_c) * denom_inv;
            } else {
                d_render_d_wb = -unnorm_c * denom_inv * denom_inv;
            }
            sum += v_color_c * d_render_d_wb;
        }
        if (use_weight_loss != 0) {
            sum += v_weight[flat_idx];
        }
        if (use_alpha_grad != 0) {
            float alpha = (denom - weight_background) * denom_inv;
            sum += v_alpha[flat_idx] * (-alpha * denom_inv);
        }
    }
    if (sum != 0.0f) {
        Simt::AtomicAdd(d_weight_background, sum);
    }
}
