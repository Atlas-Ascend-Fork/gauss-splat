#pragma once 

__simt_vf__ __launch_bounds__(2048) inline void split_alpha_grad_simt(__gm__ float* d_gs, __gm__ float* opacity, __gm__ float* vi, __gm__ float* d_opacity, __gm__ float* d_vi, int batch_size, int camera_num, int gauss_num, int total_output_channel_num, int vec_idx, int vec_num){
    int base = vec_idx * Simt::GetThreadNum<0>() + Simt::GetThreadIdx<0>();
    int stride = vec_num * Simt::GetThreadNum<0>();
    int total_count = (batch_size * camera_num) * gauss_num;
    uint64_t gauss_num_u64 = (uint64_t)(gauss_num);
    uint64_t channel_stride_u64 = (uint64_t)(total_output_channel_num) * gauss_num_u64;
    for (int i = base; i < total_count; i += stride) {
        uint64_t opoff = (uint64_t)(i);
        uint64_t batch_camera_idx = opoff / gauss_num_u64;
        uint64_t gs_index = opoff % gauss_num_u64;
        uint64_t d_gs_alpha_offset = batch_camera_idx * channel_stride_u64 + gs_index;
        float alpha_grad = d_gs[d_gs_alpha_offset];
        d_opacity[opoff] = alpha_grad * vi[opoff];
        d_vi[opoff] = alpha_grad * opacity[opoff];
    }
}