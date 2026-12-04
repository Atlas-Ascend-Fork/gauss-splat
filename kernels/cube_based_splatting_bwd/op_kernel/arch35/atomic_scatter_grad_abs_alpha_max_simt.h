#pragma once

__simt_vf__ __launch_bounds__(512) inline void atomic_scatter_grad_abs_alpha_max_simt(__gm__ int* sort_gather_gauss_idx, __ubuf__ half* alpha_max_ub, __ubuf__ bfloat16_t* d_alpha0, __ubuf__ float* gs_attr, __gm__ float* grad_abs_out, __gm__ float* alpha_max_out, uint64_t grad_abs_base_offset, uint64_t alpha_base_offset, uint64_t gather_base, int sort_tile_start_pos, int tile_gs_pos, int attr_start_pos, int count, int gauss_num, int tile_size, int cal_pixel){
    int base = Simt::GetThreadIdx<0>();
    int stride = Simt::GetThreadNum<0>();
    uint64_t gauss_num_u64 = (uint64_t)(gauss_num);
    uint64_t sort_tile_start_pos_u64 = (uint64_t)(sort_tile_start_pos);
    uint64_t tile_gs_pos_u64 = (uint64_t)(tile_gs_pos);
    int half_tile = tile_size / 2;
    for (int i = base; i < count; i += stride) {
        int attr_idx = attr_start_pos + i;
        float opacity = (float)(gs_attr[attr_idx]);
        float mean_x = (float)(gs_attr[1728 + attr_idx]);
        float mean_y = (float)(gs_attr[1728 * 2 + attr_idx]);
        float conic_11 = (float)(gs_attr[1728 * 3 + attr_idx]);
        float conic_12 = (float)(gs_attr[1728 * 4 + attr_idx]);
        float conic_22 = (float)(gs_attr[1728 * 5 + attr_idx]);
        float grad_abs_x = 0.0f;
        float grad_abs_y = 0.0f;
        float opacity_slope = opacity * 0.3525f;
        for (int pixel_idx = 0; pixel_idx < cal_pixel; pixel_idx++) {
            int px_i = pixel_idx % tile_size;
            int py_i = pixel_idx / tile_size;
            float dx = (float)(px_i - half_tile) - mean_x;
            float dy = (float)(py_i - half_tile) - mean_y;
            float d_alpha = (float)(d_alpha0[i * cal_pixel + pixel_idx]);
            float grad_x = (d_alpha * opacity_slope) * (conic_11 * dx + conic_12 * dy);
            float grad_y = (d_alpha * opacity_slope) * (conic_12 * dx + conic_22 * dy);
            if (grad_x < 0.0f) {
                grad_x = -grad_x;
            }
            if (grad_y < 0.0f) {
                grad_y = -grad_y;
            }
            grad_abs_x += grad_x;
            grad_abs_y += grad_y;
        }
        uint64_t idx_u64 = (uint64_t)(i);
        uint64_t gs_index = (uint64_t)(sort_gather_gauss_idx[((gather_base + sort_tile_start_pos_u64) + tile_gs_pos_u64) + idx_u64]);
        Simt::AtomicAdd(grad_abs_out + (grad_abs_base_offset + gs_index), grad_abs_x);
        Simt::AtomicAdd(grad_abs_out + ((grad_abs_base_offset + gauss_num_u64) + gs_index), grad_abs_y);
        Simt::AtomicMax(alpha_max_out + (alpha_base_offset + gs_index), (float)(alpha_max_ub[i]));
    }
}