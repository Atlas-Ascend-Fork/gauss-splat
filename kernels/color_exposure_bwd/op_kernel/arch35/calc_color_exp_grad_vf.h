/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CALC_COLOR_EXP_GRAD_VF_H_H
#define CALC_COLOR_EXP_GRAD_VF_H_H
#include "kernel_operator.h"
#include "simt_api/math_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/device_atomic_functions.h"

constexpr int CE_NUM_EXP = 12;
constexpr int CE_NUM_INDEX = 8;

template<int Threads, bool CalcExpGrad>
__simt_vf__ __aicore__ __launch_bounds__(Threads)
    inline void CalcGradUseGrid(
        __ubuf__ float *colors, __ubuf__ float *vColorsIn,
        __ubuf__ float *vColorsOut, __ubuf__ float *vExposure,
        __ubuf__ float *gridExposure, __ubuf__ float *weight,
        __ubuf__ int32_t *index, uint32_t validTaskNum, uint32_t taskNum,
        int32_t gh, int32_t gd, bool clamp
    )
{
    const int tid = static_cast<int>(AscendC::Simt::GetThreadIdx());
    const int stride = static_cast<int>(AscendC::Simt::GetThreadNum());
    float w[CE_NUM_INDEX] = { 0.0f };
    int id[CE_NUM_INDEX] = { 0 };
    for (int i = tid; i < validTaskNum; i+=stride) {
        // calculate weight
        float wx_r = weight[i];
        float wx_l = 1.0f - wx_r;
        float wy_r = weight[i + taskNum];
        float wy_l = 1.0f - wy_r;
        float wz_r = weight[i + 2 * taskNum];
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
        int idx = index[i];
        int idy = index[i + taskNum];
        int idz = index[i + 2 * taskNum];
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
                exposure[j] += wk * gridExposure[rowBase + j];
            }
        }

        float cr = colors[i];
        float cg = colors[i + taskNum];
        float cb = colors[i + 2 * taskNum];
        float vr = vColorsIn[i];
        float vg = vColorsIn[i + taskNum];
        float vb = vColorsIn[i + 2 * taskNum];

        if (clamp) {
            // apply exposure
            float cr0 = exposure[0] * cr + exposure[1] * cg + exposure[2] * cb + exposure[3];
            float cg0 = exposure[4] * cr + exposure[5] * cg + exposure[6] * cb + exposure[7];
            float cb0 = exposure[8] * cr + exposure[9] * cg + exposure[10] * cb + exposure[11];
            if (cr0 < 0.0f) vr = 0.0f;
            if (cg0 < 0.0f) vg = 0.0f;
            if (cb0 < 0.0f) vb = 0.0f;
        }

        // v_colors_out = exposure.a^T * v_colors_in
        vColorsOut[i] = exposure[0] * vr + exposure[4] * vg + exposure[8] * vb;
        vColorsOut[i + taskNum] = exposure[1] * vr + exposure[5] * vg + exposure[9] * vb;
        vColorsOut[i + 2 * taskNum] = exposure[2] * vr + exposure[6] * vg + exposure[10] * vb;

        if constexpr (CalcExpGrad) {
            // v_exposure = {out_dot(colors, v_colors_in), v_colors_in}
            exposure[0] = cr * vr;
            exposure[1] = cg * vr;
            exposure[2] = cb * vr;
            exposure[3] = vr;
            exposure[4] = cr * vg;
            exposure[5] = cg * vg;
            exposure[6] = cb * vg;
            exposure[7] = vg;
            exposure[8] = cr * vb;
            exposure[9] = cg * vb;
            exposure[10] = cb * vb;
            exposure[11] = vb;

            // calculate grid exposure grad
            for (int k = 0; k < CE_NUM_INDEX; k++) {
                const int rowBase = id[k] * CE_NUM_EXP;
                const float wk = w[k];
                for (int j = 0; j < CE_NUM_EXP; j++) {
                    asc_atomic_add(vExposure + rowBase + j, wk * exposure[j]);
                }
            }
        }
    }
}

template<int Threads, bool CalcExpGrad>
__simt_vf__ __aicore__ __launch_bounds__(Threads)
    inline void CalcGradGlobal(
        __ubuf__ float *colors, __ubuf__ float *vColorsIn,
        __ubuf__ float *vColorsOut, __ubuf__ float *vExposure,
        __ubuf__ float *exposure, uint32_t validTaskNum,
        uint32_t taskNum, bool clamp
    )
{
    const int tid = static_cast<int>(AscendC::Simt::GetThreadIdx());
    const int stride = static_cast<int>(AscendC::Simt::GetThreadNum());
    for (int i = tid; i < validTaskNum; i+=stride) {
        float cr = colors[i];
        float cg = colors[i + taskNum];
        float cb = colors[i + 2 * taskNum];
        float vr = vColorsIn[i];
        float vg = vColorsIn[i + taskNum];
        float vb = vColorsIn[i + 2 * taskNum];

        if (clamp) {
            // apply exposure
            float cr0 = exposure[0] * cr + exposure[1] * cg + exposure[2] * cb + exposure[3];
            float cg0 = exposure[4] * cr + exposure[5] * cg + exposure[6] * cb + exposure[7];
            float cb0 = exposure[8] * cr + exposure[9] * cg + exposure[10] * cb + exposure[11];
            if (cr0 < 0.0f) vr = 0.0f;
            if (cg0 < 0.0f) vg = 0.0f;
            if (cb0 < 0.0f) vb = 0.0f;
        }

        // v_colors_out = exposure.a^T * v_colors_in
        vColorsOut[i] = exposure[0] * vr + exposure[4] * vg + exposure[8] * vb;
        vColorsOut[i + taskNum] = exposure[1] * vr + exposure[5] * vg + exposure[9] * vb;
        vColorsOut[i + 2 * taskNum] = exposure[2] * vr + exposure[6] * vg + exposure[10] * vb;

        if constexpr (CalcExpGrad) {
            // v_exposure = {out_dot(colors, v_colors_in), v_colors_in}
            asc_atomic_add(vExposure, cr * vr);
            asc_atomic_add(vExposure + 1, cg * vr);
            asc_atomic_add(vExposure + 2, cb * vr);
            asc_atomic_add(vExposure + 3, vr);
            asc_atomic_add(vExposure + 4, cr * vg);
            asc_atomic_add(vExposure + 5, cg * vg);
            asc_atomic_add(vExposure + 6, cb * vg);
            asc_atomic_add(vExposure + 7, vg);
            asc_atomic_add(vExposure + 8, cr * vb);
            asc_atomic_add(vExposure + 9, cg * vb);
            asc_atomic_add(vExposure + 10, cb * vb);
            asc_atomic_add(vExposure + 11, vb);
        }
    }
}

#endif // CALC_COLOR_EXP_GRAD_VF_H_H