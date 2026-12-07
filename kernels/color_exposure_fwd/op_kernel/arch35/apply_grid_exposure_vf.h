/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef APPLY_GRID_EXPOSURE_VF_H_H
#define APPLY_GRID_EXPOSURE_VF_H_H
#include "kernel_operator.h"
#include "simt_api/device_functions.h"
#include "simt_api/math_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/device_atomic_functions.h"

constexpr int CE_NUM_EXP = 12;
constexpr int CE_NUM_INDEX = 8;

template<int Threads>
__simt_vf__ __aicore__ __launch_bounds__(Threads)
    inline void ApplyGridExposureVF(
        __ubuf__ float *means2d, __ubuf__ int32_t *index, __ubuf__ float *weight,
        __ubuf__ float *gridExp, __ubuf__ float *colors, __ubuf__ float *colorsOut,
        bool clamp, uint32_t validTaskNum, uint32_t taskNum, int32_t gw, int32_t gh,
        int32_t gd, float width, float height
    )
{
    const int tid = static_cast<int>(AscendC::Simt::GetThreadIdx());
    const int stride = static_cast<int>(AscendC::Simt::GetThreadNum());
    float w[CE_NUM_INDEX] = { 0.0f };
    int id[CE_NUM_INDEX] = { 0 };
    for (int i = tid; i < validTaskNum; i+=stride) {
        // calculate grey
        float cr = colors[i];
        float cg = colors[i + taskNum];
        float cb = colors[i + 2 * taskNum];
        float grey = 0.299f * cr + 0.587f * cg + 0.114f * cb;
    
        // mapping to grid
        float mx = means2d[i];
        float my = means2d[i + taskNum];
        float gx = __saturatef(mx / width) * (gw - 1.0f);
        float gy = __saturatef(my / height) * (gh - 1.0f);
        float gz = __saturatef(grey) * (gd - 1.0f);
    
        // calculate indices
        int idx = int(gx);
        int idy = int(gy);
        int idz = int(gz);
        float wx_r = gx - (float)idx;
        float wy_r = gy - (float)idy;
        float wz_r = gz - (float)idz;

        // edge check
        if (idx == (gw - 1)) {
            idx -= 1;
            wx_r = 1.0f;
        }
    
        if (idy == (gh - 1)) {
            idy -= 1;
            wy_r = 1.0f;
        }
    
        if (idz == (gd - 1)) {
            idz -= 1;
            wz_r = 1.0f;
        }

        // calculate weight
        float wx_l = 1.0f - wx_r;
        float wy_l = 1.0f - wy_r;
        float wz_l = 1.0f - wz_r;
        w[0] = wx_l * wy_l * wz_l;
        w[1] = wx_l * wy_l * wz_r;
        w[2] = wx_l * wy_r * wz_l;
        w[3] = wx_l * wy_r * wz_r;
        w[4] = wx_r * wy_l * wz_l;
        w[5] = wx_r * wy_l * wz_r;
        w[6] = wx_r * wy_r * wz_l;
        w[7] = wx_r * wy_r * wz_r;

        // calculate id
        id[0] = (idx * gh + idy) * gd + idz;
        id[1] = id[0] + 1;
        id[2] = id[0] + gd;
        id[3] = id[2] + 1;
        id[4] = id[0] + gh * gd;
        id[5] = id[4] + 1;
        id[6] = id[4] + gd;
        id[7] = id[6] + 1;

        // interpolate
        float exposure[CE_NUM_EXP] = { 0.0f };
        for (int k = 0; k < CE_NUM_INDEX; k++) {
            const int rowBase = id[k] * CE_NUM_EXP;
            const float wk = w[k];
            for (int j = 0; j < CE_NUM_EXP; j++) {
                exposure[j] += wk * gridExp[rowBase + j];
            }
        }

        // apply grid exposure
        float cr0 = exposure[0] * cr + exposure[1] * cg + exposure[2] * cb + exposure[3];
        float cg0 = exposure[4] * cr + exposure[5] * cg + exposure[6] * cb + exposure[7];
        float cb0 = exposure[8] * cr + exposure[9] * cg + exposure[10] * cb + exposure[11];
        if (clamp) {
            cr0 = max(cr0, 0.0f);
            cg0 = max(cg0, 0.0f);
            cb0 = max(cb0, 0.0f);
        }
        colorsOut[i] = cr0;
        colorsOut[i + taskNum] = cg0;
        colorsOut[i + 2 * taskNum] = cb0;

        index[i] = idx;
        index[i + taskNum] = idy;
        index[i + 2 * taskNum] = idz;
        weight[i] = wx_r;
        weight[i + taskNum] = wy_r;
        weight[i + 2 * taskNum] = wz_r;
    }
}
#endif // APPLY_GRID_EXPOSURE_VF_H_H