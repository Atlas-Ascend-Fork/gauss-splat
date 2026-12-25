/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "simt_api/device_functions.h"

__simt_vf__ __launch_bounds__(512) inline void load_mask_geometry(__gm__ float *means, __gm__ float *quats,
                                                                  __gm__ float *scales, __gm__ float *opacity,
                                                                  __gm__ float *noise, __ubuf__ int *flags,
                                                                  __gm__ int *bases, __ubuf__ int *ranks,
                                                                  __ubuf__ float *tile, int start, int count, int n,
                                                                  int splits, int block, int blocks, int long_axis)
{
    int lanes = (((count + 64) - 1) / 64) * 64;
    for (int lane = Simt::GetThreadIdx<0>(); lane < lanes; lane += Simt::GetThreadNum<0>()) {
        for (int row = 0; row < 17; row++) {
            tile[row * 896 + lane] = 0.0f;
        }
        tile[3 * 896 + lane] = 1.0f;
        tile[7 * 896 + lane] = 1.0f;
        tile[8 * 896 + lane] = 1.0f;
        tile[9 * 896 + lane] = 1.0f;
        if (lane < count) {
            int source = start + lane;
            if (flags[896 + lane]) {
                int rank = (bases[blocks + block] + ranks[896 + lane]) - 1;
                for (int axis = 0; axis < 3; axis++) {
                    tile[axis * 896 + lane] = means[axis * n + source];
                    tile[(7 + axis) * 896 + lane] = scales[axis * n + source];
                }
                for (int channel = 0; channel < 4; channel++) {
                    tile[(3 + channel) * 896 + lane] = quats[channel * n + source];
                }
                tile[10 * 896 + lane] = opacity[source];
                if (long_axis == 0) {
                    for (int child = 0; child < 2; child++) {
                        for (int dim = 0; dim < 3; dim++) {
                            tile[((11 + 3 * child) + dim) * 896 + lane] =
                                noise[((dim * 2) * splits + child * splits) + rank];
                        }
                    }
                }
            }
        }
    }
}
