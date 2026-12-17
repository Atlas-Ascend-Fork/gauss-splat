#pragma once

__simt_vf__ __launch_bounds__(512) inline void build_cbs_sorted_metadata(__gm__ float* gs_duplicated_features, __gm__ float* gs_duplicated_rgbd, __gm__ int* sort_gather_tilekey_depth, __gm__ int* unsort_gather_gauss_idx, __gm__ int* sort_indices, __gm__ float* means2d, __gm__ float* opacity, __gm__ float* vi, __gm__ float* conics, __gm__ float* colors, __gm__ float* depths, __gm__ float* tile_grid, __gm__ int* sort_gather_gauss_idx, __gm__ int* tile_gs_num, __gm__ int* tile_gs_start_pos, int bc_idx, int bc_offset, int vec_idx, int vec_num, int num_tile, int base_offset, int gauss_num, int color_dims, int total_gauss_all_tiles, int tile_size){
    int stride = Simt::GetThreadNum<0>() * vec_num;
    int idx = Simt::GetThreadIdx<0>() + vec_idx * Simt::GetThreadNum<0>();
    int invalid_prefix_num = 0;
    float float_tile_size = (float)(tile_size / 2);
    int lower = 0;
    int upper = total_gauss_all_tiles;
    for (int bs_iter = 0; bs_iter < 32; bs_iter++) {
        if (lower < upper) {
            int mid = (lower + upper) / 2;
            int key = sort_gather_tilekey_depth[bc_offset + mid];
            if (key < 0) {
                lower = mid + 1;
            } else {
                upper = mid;
            }
        }
    }
    invalid_prefix_num = lower;
    for (int pos = idx; pos < total_gauss_all_tiles; pos += stride) {
        int gauss_idx = unsort_gather_gauss_idx[bc_offset + sort_indices[bc_offset + pos]];
        sort_gather_gauss_idx[bc_offset + pos] = gauss_idx;
        int tileId = sort_gather_tilekey_depth[bc_offset + pos];
        // HARDEN：越界的 tileId / gauss_idx 会变成野 tile_grid、opacity、means2d 读（花屏/黑块）。
        if (tileId >= 0 && tileId < num_tile && gauss_idx >= 0 && gauss_idx < gauss_num) {
            int dupl_offset = pos - invalid_prefix_num;
            float tileX = tile_grid[tileId * 2 + 1] + float_tile_size;
            float tileY = tile_grid[tileId * 2 + 0] + float_tile_size;
            gs_duplicated_features[dupl_offset + bc_offset * 6] = opacity[base_offset + gauss_idx] * vi[base_offset + gauss_idx];
            gs_duplicated_features[dupl_offset + total_gauss_all_tiles + bc_offset * 6] = means2d[base_offset * 2 + gauss_idx] -tileX;
            gs_duplicated_features[dupl_offset + total_gauss_all_tiles * 2 + bc_offset * 6] = means2d[base_offset * 2 + gauss_idx + gauss_num] - tileY;
            gs_duplicated_features[dupl_offset + total_gauss_all_tiles * 3 + bc_offset * 6] = conics[base_offset * 3 + gauss_idx];
            gs_duplicated_features[dupl_offset + total_gauss_all_tiles * 4 + bc_offset * 6] = conics[base_offset * 3 + gauss_idx + gauss_num];
            gs_duplicated_features[dupl_offset + total_gauss_all_tiles * 5 + bc_offset * 6] = conics[base_offset * 3 + gauss_idx + gauss_num * 2];
            for (int cidx = 0; cidx < color_dims; cidx++) {
                gs_duplicated_rgbd[dupl_offset + total_gauss_all_tiles * cidx + bc_offset * (color_dims + 2)] = colors[base_offset * color_dims + gauss_idx + gauss_num * cidx];
            }
            gs_duplicated_rgbd[dupl_offset + total_gauss_all_tiles * color_dims + bc_offset * (color_dims + 2)] = depths[base_offset + gauss_idx];
            gs_duplicated_rgbd[dupl_offset + total_gauss_all_tiles * (color_dims + 1) + bc_offset * (color_dims + 2)] = 1.0f;
        }
    }
    for (int tile_idx = idx; tile_idx < num_tile; tile_idx += stride) {
        lower = 0;
        upper = total_gauss_all_tiles;
        for (int bs_iter = 0; bs_iter < 32; bs_iter++) {
            if (lower < upper) {
                int mid = (lower + upper) / 2;
                int key = sort_gather_tilekey_depth[bc_offset + mid];
                if (key < tile_idx) {
                    lower = mid + 1;
                } else {
                    upper = mid;
                }
            }
        }
        int start_pos = lower;
        lower = 0;
        upper = total_gauss_all_tiles;
        for (int bs_iter = 0; bs_iter < 32; bs_iter++) {
            if (lower < upper) {
                int mid = (lower + upper) / 2;
                int key = sort_gather_tilekey_depth[bc_offset + mid];
                if (key <= tile_idx) {
                    lower = mid + 1;
                } else {
                    upper = mid;
                }
            }
        }
        int end_pos = lower;
        tile_gs_num[bc_idx * num_tile + tile_idx] = end_pos - start_pos;
        tile_gs_start_pos[bc_idx * num_tile + tile_idx] = end_pos - invalid_prefix_num;
    }
}