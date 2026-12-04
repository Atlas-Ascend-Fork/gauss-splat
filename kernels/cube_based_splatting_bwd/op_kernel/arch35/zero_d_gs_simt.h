#pragma once

__simt_vf__ __launch_bounds__(2048) inline void zero_d_gs_simt(__gm__ float* out, int total_count, int vec_idx, int vec_num){
    int base = vec_idx * Simt::GetThreadNum<0>() + Simt::GetThreadIdx<0>();
    int stride = vec_num * Simt::GetThreadNum<0>();
    for (int i = base; i < total_count; i += stride) {
        out[i] = 0.0f;
    }
}