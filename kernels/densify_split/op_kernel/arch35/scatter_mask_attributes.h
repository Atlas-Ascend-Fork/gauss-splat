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

__simt_vf__ __launch_bounds__(1024) inline void scatter_mask_attributes(
    __gm__ float *means, __gm__ float *quats, __gm__ float *raw_scales, __gm__ float *raw_opacity, __gm__ float *dc,
    __gm__ float *sh, __gm__ float *features_do, __gm__ float *ro, __gm__ uint8_t *clone_mask,
    __gm__ uint8_t *split_mask, __gm__ int *bases, __ubuf__ int *ranks, __ubuf__ float *result, __gm__ float *om,
    __gm__ float *oq, __gm__ float *os, __gm__ float *oo, __gm__ float *odc, __gm__ float *osh, __gm__ float *odo,
    __gm__ float *oro, int start, int count, int n, int m, int clones, int splits, int block, int blocks, int fdc,
    int fsh, int fdo, int fro)
{
    for (int lane = Simt::GetThreadIdx<0>(); lane < count; lane += Simt::GetThreadNum<0>()) {
        int source = start + lane;
        int copies = 0;
        int target = 0;
        int is_split = 0;
        if (clone_mask[source]) {
            copies = 1;
            target = (bases[block] + ranks[lane]) - 1;
        } else if (split_mask[source]) {
            copies = 2;
            is_split = 1;
            target = ((clones + bases[blocks + block]) + ranks[896 + lane]) - 1;
        }
        for (int child = 0; child < copies; child++) {
            int dest = target + child * splits;
            for (int axis = 0; axis < 3; axis++) {
                if (is_split == 1) {
                    om[axis * m + dest] = result[(child * 3 + axis) * 896 + lane];
                    os[axis * m + dest] = result[(6 + axis) * 896 + lane];
                } else {
                    om[axis * m + dest] = means[axis * n + source];
                    os[axis * m + dest] = raw_scales[axis * n + source];
                }
            }
            if (is_split == 1) {
                oo[dest] = result[9 * 896 + lane];
            } else {
                oo[dest] = raw_opacity[source];
            }
            for (int q = 0; q < 4; q++) {
                oq[q * m + dest] = quats[q * n + source];
            }
            for (int d = 0; d < fdc; d++) {
                odc[d * m + dest] = dc[d * n + source];
            }
            for (int h = 0; h < fsh; h++) {
                osh[h * m + dest] = sh[h * n + source];
            }
            for (int f = 0; f < fdo; f++) {
                odo[f * m + dest] = features_do[f * n + source];
            }
            for (int r = 0; r < fro; r++) {
                oro[r * m + dest] = ro[r * n + source];
            }
        }
    }
}
