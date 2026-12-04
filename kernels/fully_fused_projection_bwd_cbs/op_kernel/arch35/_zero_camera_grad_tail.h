#pragma once

__simt_vf__ __launch_bounds__(256) inline void _zero_camera_grad_tail(__ubuf__ float* camera_grad_ub, int valid_cols){
    for (int flat = Simt::GetThreadIdx<0>(); flat < 16 * 64; flat += Simt::GetThreadNum<0>()) {
        if ((flat % 64) >= valid_cols) {
            camera_grad_ub[flat] = 0.0f;
        }
    }
}