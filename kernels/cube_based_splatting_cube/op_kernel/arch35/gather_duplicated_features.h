#pragma once

__simt_vf__ __launch_bounds__(512) inline void gather_duplicated_features(__gm__ bfloat16_t* gs_duplicated_features, __gm__ bfloat16_t* gs_duplicated_rgbd, __gm__ int* sort_gather_tilekey_depth, __gm__ int* sort_gather_gauss_idx, __gm__ float* means2d, __gm__ float* opacity, __gm__ float* conics, __gm__ float* colors, __gm__ float* depths, __gm__ int* tile_gs_start_pos, __gm__ float* tile_grid, int bc_offset, int vec_idx, int tile_num, int base_offset, int gauss_num, int sort_offset, int color_dims, int total_gauss_all_tiles, int tile_size, int num_tile){
    int stride = Simt::GetThreadNum<0>() * 64;
    int idx = Simt::GetThreadIdx<0>() + vec_idx * Simt::GetThreadNum<0>() + sort_offset;
    float float_tile_size = (float)(tile_size / 2);
    for (int thread_loop_idx = idx; thread_loop_idx < total_gauss_all_tiles; thread_loop_idx += stride) {
        int dupl_offset = thread_loop_idx - sort_offset;
        int gauss_idx = sort_gather_gauss_idx[thread_loop_idx + bc_offset];
        int tileId = sort_gather_tilekey_depth[thread_loop_idx + bc_offset];
        // HARDEN：padding 项（-1）与越界 id 直接跳过，避免野地址读。
        if (tileId < 0 || tileId >= num_tile || gauss_idx < 0 || gauss_idx >= gauss_num) {
            continue;
        }
        float tileX = tile_grid[tileId * 2 + 1] + float_tile_size;
        float tileY = tile_grid[tileId * 2 + 0] + float_tile_size;
        gs_duplicated_features[dupl_offset + bc_offset * 6] = (bfloat16_t)(opacity[base_offset + gauss_idx]);
        gs_duplicated_features[dupl_offset + total_gauss_all_tiles + bc_offset * 6] = (bfloat16_t)(means2d[base_offset * 2 + gauss_idx] - tileX);
        gs_duplicated_features[dupl_offset + total_gauss_all_tiles * 2 + bc_offset * 6] = (bfloat16_t)(means2d[base_offset * 2 + gauss_idx + gauss_num] - tileY);
        gs_duplicated_features[dupl_offset + total_gauss_all_tiles * 3 + bc_offset * 6] = (bfloat16_t)(conics[base_offset * 3 + gauss_idx]);
        gs_duplicated_features[dupl_offset + total_gauss_all_tiles * 4 + bc_offset * 6] = (bfloat16_t)(conics[base_offset * 3 + gauss_idx + gauss_num]);
        gs_duplicated_features[dupl_offset + total_gauss_all_tiles * 5 + bc_offset * 6] = (bfloat16_t)(conics[base_offset * 3 + gauss_idx + gauss_num * 2]);
        for (int cidx = 0; cidx < color_dims; cidx++) {
            gs_duplicated_rgbd[dupl_offset + total_gauss_all_tiles * cidx + bc_offset * (color_dims + 2)] = (bfloat16_t)(colors[base_offset * color_dims + gauss_idx + gauss_num * cidx]);
        }
        gs_duplicated_rgbd[dupl_offset + total_gauss_all_tiles * color_dims + bc_offset * (color_dims + 2)] = (bfloat16_t)(depths[base_offset + gauss_idx]);
        gs_duplicated_rgbd[dupl_offset + total_gauss_all_tiles * (color_dims + 1) + bc_offset * (color_dims + 2)] = (bfloat16_t)(1.0f);
    }
}
