#pragma once

__simt_vf__ __launch_bounds__(512) inline void atomic_add_scatter_feature_simt(__gm__ int* sort_gather_gauss_idx, __ubuf__ float* d_gs_feature, __gm__ float* out, uint64_t base_offset, uint64_t gather_base, int sort_tile_start_pos, int tile_gs_pos, int count, int gauss_num, int gather_len){
    int base = Simt::GetThreadIdx<0>();
    int stride = Simt::GetThreadNum<0>();
    int feature_channel_num = 6;
    int gs_feature_offset = (48 * 8) / 2;
    uint64_t gauss_num_u64 = (uint64_t)(gauss_num);
    uint64_t sort_tile_start_pos_u64 = (uint64_t)(sort_tile_start_pos);
    uint64_t tile_gs_pos_u64 = (uint64_t)(tile_gs_pos);
    for (int i = base; i < count * feature_channel_num; i += stride) {
        int rem = i % feature_channel_num;
        int idx = i / feature_channel_num;
        uint64_t idx_u64 = (uint64_t)(idx);
        // 加固：越界/负的 gather id 不得转成 uint64 后落到野地址。
        int rel = sort_tile_start_pos + tile_gs_pos + idx;
        if (rel < 0 || rel >= gather_len) {
            continue;
        }
        int raw_idx = (int)(sort_gather_gauss_idx[((gather_base + sort_tile_start_pos_u64) + tile_gs_pos_u64) + idx_u64]);
        if (raw_idx < 0 || raw_idx >= gauss_num) {
            continue;
        }
        uint64_t gs_index = (uint64_t)(raw_idx);
        uint64_t out_offset = (base_offset + gs_index) + (uint64_t)(rem) * gauss_num_u64;
        int src_idx = idx + rem * gs_feature_offset;
        float val_feature = d_gs_feature[src_idx];
        Simt::AtomicAdd(out + (out_offset), val_feature);
    }
}
