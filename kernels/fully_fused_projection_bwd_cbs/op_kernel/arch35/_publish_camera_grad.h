#pragma once

__simt_vf__ __launch_bounds__(128) inline void _publish_camera_grad(__ubuf__ float* camera_grad_ub, __gm__ float* v_viewmats, __gm__ float* v_ks, int slice_idx){
    if (Simt::GetThreadIdx<0>() == 0) {
        int view_base = slice_idx * 16;
        int k_base = slice_idx * 9;
        Simt::AtomicAdd(v_viewmats + (view_base + 0), camera_grad_ub[0 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 1), camera_grad_ub[1 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 2), camera_grad_ub[2 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 4), camera_grad_ub[3 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 5), camera_grad_ub[4 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 6), camera_grad_ub[5 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 8), camera_grad_ub[6 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 9), camera_grad_ub[7 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 10), camera_grad_ub[8 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 3), camera_grad_ub[9 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 7), camera_grad_ub[10 * 64]);
        Simt::AtomicAdd(v_viewmats + (view_base + 11), camera_grad_ub[11 * 64]);
        Simt::AtomicAdd(v_ks + (k_base + 0), camera_grad_ub[12 * 64]);
        Simt::AtomicAdd(v_ks + (k_base + 4), camera_grad_ub[13 * 64]);
        Simt::AtomicAdd(v_ks + (k_base + 2), camera_grad_ub[14 * 64]);
        Simt::AtomicAdd(v_ks + (k_base + 5), camera_grad_ub[15 * 64]);
    }
}