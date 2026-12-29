#pragma once

__simt_vf__ __launch_bounds__(1024) inline void apply_background_render_simt(__gm__ float* unnorm_render_result, __gm__ float* render_result, __gm__ float* render_weight, __gm__ float* render_alpha, __gm__ int* tile_gs_num, __gm__ float* bg_color, __gm__ float* weight_background_gm, int vec_idx, int vec_num, int batch_size, int camera_num, int num_tile, int cal_pixel, int color_dims){
    int stride = Simt::GetThreadNum<0>() * vec_num;
    int total_pixel = batch_size * camera_num * num_tile * cal_pixel;
    int input_weight_channel = color_dims + 1;
    int input_channel_stride = 16;
    int output_channel_stride = color_dims + 1;
    float eps = 0.0001f;
    float denom = 0.0f;
    float weight_background = weight_background_gm[0];
    for (int flat_idx = Simt::GetThreadIdx<0>() + vec_idx * Simt::GetThreadNum<0>(); flat_idx < total_pixel; flat_idx += stride) {
        int pixel_idx = flat_idx % cal_pixel;
        int tile_linear = flat_idx / cal_pixel;
        int tile_idx = tile_linear % num_tile;
        int camera_linear = tile_linear / num_tile;
        int camera_idx = camera_linear % camera_num;
        int batch_idx = camera_linear / camera_num;
        int tile_meta_idx = (batch_idx * camera_num + camera_idx) * num_tile + tile_idx;
        int input_base = tile_linear * input_channel_stride * cal_pixel + pixel_idx;
        int output_base = tile_linear * output_channel_stride * cal_pixel + pixel_idx;
        if (tile_gs_num[tile_meta_idx] == 0) {
            render_result[output_base] = bg_color[0];
            render_result[output_base + cal_pixel] = bg_color[1];
            render_result[output_base + cal_pixel * 2] = bg_color[2];
            for (int cidx = 3; cidx < color_dims + 1; cidx++) {
                render_result[output_base + cidx * cal_pixel] = 0.0f;
            }
            render_weight[flat_idx] = 0.0f;
            render_alpha[flat_idx] = 0.0f;
        } else {
            denom = unnorm_render_result[input_base + input_weight_channel * cal_pixel] + weight_background;
            if (!(denom > eps)) {
                denom = eps;
            }
            render_result[output_base] = (unnorm_render_result[input_base] + weight_background * bg_color[0]) / denom;
            render_result[output_base + cal_pixel] = (unnorm_render_result[input_base + cal_pixel] + weight_background * bg_color[1]) / denom;
            render_result[output_base + cal_pixel * 2] = (unnorm_render_result[input_base + cal_pixel * 2] + weight_background * bg_color[2]) / denom;
            for (int cidx = 3; cidx < color_dims + 1; cidx++) {
                render_result[output_base + cidx * cal_pixel] = unnorm_render_result[input_base + cidx * cal_pixel] / denom;
            }
            render_weight[flat_idx] = denom;
            // alpha = 1 - wb/denom = (denom - wb)/denom
            render_alpha[flat_idx] = (denom - weight_background) / denom;
        }
    }
}