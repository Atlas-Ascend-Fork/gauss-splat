#pragma once

__simt_vf__ __launch_bounds__(512) inline void atomic_add_scatter_color_simt(__gm__ int* sort_gather_gauss_idx, __ubuf__ float* d_gs_color, __ubuf__ float* grad_abs_local, __ubuf__ half* alpha_max_local, __gm__ float* out, __gm__ float* grad_abs_out, __gm__ float* alpha_max_out, uint64_t base_offset, uint64_t grad_abs_base_offset, uint64_t alpha_base_offset, uint64_t gather_base, int sort_tile_start_pos, int tile_gs_pos, int count, int grad_tile_gs_pos, int grad_count, int gauss_num, int render_channel_num, int color_channel_num_pad, int gather_len){
    int base = Simt::GetThreadIdx<0>();
    int stride = Simt::GetThreadNum<0>();
    int color_channel_base = 6;
    int grad_block_size = 48 / 2;
    uint64_t gauss_num_u64 = (uint64_t)(gauss_num);
    uint64_t sort_tile_start_pos_u64 = (uint64_t)(sort_tile_start_pos);
    uint64_t tile_gs_pos_u64 = (uint64_t)(tile_gs_pos);
    uint64_t grad_tile_gs_pos_u64 = (uint64_t)(grad_tile_gs_pos);
    for (int i = base; i < count * render_channel_num; i += stride) {
        int rem = i % render_channel_num;
        int idx = i / render_channel_num;
        // 加固：越界/负的 gather id 不得转成 uint64 后落到野地址。
        int rel = sort_tile_start_pos + tile_gs_pos + idx;
        if (rel < 0 || rel >= gather_len) {
            continue;
        }
        int raw_idx = (int)(sort_gather_gauss_idx[((gather_base + sort_tile_start_pos_u64) + tile_gs_pos_u64) + (uint64_t)(idx)]);
        if (raw_idx < 0 || raw_idx >= gauss_num) {
            continue;
        }
        uint64_t gs_index = (uint64_t)(raw_idx);
        int out_channel = rem + color_channel_base;
        uint64_t out_offset = (base_offset + gs_index) + (uint64_t)(out_channel) * gauss_num_u64;
        int src_idx = idx * color_channel_num_pad + rem;
        float val_color = d_gs_color[src_idx];
        Simt::AtomicAdd(out + (out_offset), val_color);
    }
    for (int i = base; i < grad_count; i += stride) {
        int grad_block = i / grad_block_size;
        int grad_in_block = i % grad_block_size;
        int grad_scatter_pos = grad_block * 48 + grad_in_block;
        uint64_t grad_scatter_pos_u64 = (uint64_t)(grad_scatter_pos);
        int grad_rel = sort_tile_start_pos + grad_tile_gs_pos + grad_scatter_pos;
        if (grad_rel < 0 || grad_rel >= gather_len) {
            continue;
        }
        int grad_raw_idx = (int)(sort_gather_gauss_idx[((gather_base + sort_tile_start_pos_u64) + grad_tile_gs_pos_u64) + grad_scatter_pos_u64]);
        if (grad_raw_idx < 0 || grad_raw_idx >= gauss_num) {
            continue;
        }
        uint64_t gs_index = (uint64_t)(grad_raw_idx);
        Simt::AtomicAdd(grad_abs_out + (grad_abs_base_offset + gs_index), grad_abs_local[2 * i]);
        Simt::AtomicAdd(grad_abs_out + ((grad_abs_base_offset + gauss_num_u64) + gs_index), grad_abs_local[2 * i + 1]);
        Simt::AtomicMax(alpha_max_out + (alpha_base_offset + gs_index), (float)(alpha_max_local[i]));
    }
}
