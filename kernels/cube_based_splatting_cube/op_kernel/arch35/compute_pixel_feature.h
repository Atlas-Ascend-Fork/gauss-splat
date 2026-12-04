#pragma once

__simt_vf__ __launch_bounds__(256) inline void compute_pixel_feature(__ubuf__ bfloat16_t* pixel_feature_out, int tile_size){
    int half_tile = tile_size / 2;
    int cal_pixel = tile_size * tile_size;
    for (int idx = Simt::GetThreadIdx<0>(); idx < cal_pixel; idx += Simt::GetThreadNum<0>()) {
        int i = idx / tile_size;
        int j = idx % tile_size;
        bfloat16_t coord_reg = (bfloat16_t)(j - half_tile);
        pixel_feature_out[idx] = (bfloat16_t)(1.0f);
        pixel_feature_out[cal_pixel + idx] = coord_reg;
        bfloat16_t py_val = (bfloat16_t)(i - half_tile);
        pixel_feature_out[cal_pixel * 2 + idx] = py_val;
        bfloat16_t px_sq = (bfloat16_t)(coord_reg * coord_reg);
        pixel_feature_out[cal_pixel * 3 + idx] = px_sq;
        bfloat16_t px_py = (bfloat16_t)(coord_reg * py_val);
        pixel_feature_out[cal_pixel * 4 + idx] = px_py;
        bfloat16_t py_sq = (bfloat16_t)(py_val * py_val);
        pixel_feature_out[cal_pixel * 5 + idx] = py_sq;
    }
}
