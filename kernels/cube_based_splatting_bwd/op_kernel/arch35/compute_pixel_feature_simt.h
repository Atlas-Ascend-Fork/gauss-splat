#pragma once

__simt_vf__ __launch_bounds__(256) inline void compute_pixel_feature_simt(__ubuf__ bfloat16_t* pixel_feature_out, int tile_size){
    int base = Simt::GetThreadIdx<0>();
    int stride = Simt::GetThreadNum<0>();
    int cal_pixel = tile_size * tile_size;
    int bfloat16_tile = tile_size / 2;
    for (int i = base; i < cal_pixel; i += stride) {
        int px_i = i % tile_size;
        int py_i = i / tile_size;
        float px = (float)(px_i - bfloat16_tile);
        float py = (float)(py_i - bfloat16_tile);
        pixel_feature_out[i] = (bfloat16_t)(1.0f);
        pixel_feature_out[cal_pixel + i] = (bfloat16_t)(px);
        pixel_feature_out[cal_pixel * 2 + i] = (bfloat16_t)(py);
        pixel_feature_out[cal_pixel * 3 + i] = (bfloat16_t)(px * px);
        pixel_feature_out[cal_pixel * 4 + i] = (bfloat16_t)(px * py);
        pixel_feature_out[cal_pixel * 5 + i] = (bfloat16_t)(py * py);
    }
}
