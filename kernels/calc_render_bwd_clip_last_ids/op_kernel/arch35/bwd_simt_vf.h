/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Reverse rendering with Kahan log-state or optional multiplicative transmittance.
// One thread owns two pixels (tid and tid + Threads): the per-pixel state
// (Kahan sum/error, cumulative sums, vColor/vDepth, coordinates, lastIds, T_K
// seed) is held in two independent states, visited by an unrolled loop. Each
// pixel runs under its own per-lane predicate; the warp-wide asc_any
// votes only form `contributed`, so the aggregation below stays warp-uniform
// and the redundant per-pixel entry votes are gone.
//
// Cross-warp aggregation: the ten lane partials of a (tile, gaussian) are
// merged by lanes 0..9 with the SIMT hardware UB atomic (asc_atomic_add on a
// __ubuf__ float*) into a per-batch accumulator accUb[slot][attribute]
// (KERNEL_GS_PER_BATCH * NUM_GS_ATTRIBUTES floats).  One block-wide barrier
// after the bounded accumulator clear and one after the gaussian loop publish
// it; the flush then issues exactly one ten-lane global atomic set per
// (tile, gaussian) -- lane l adds attribute l for l < 10 -- and skips slots
// whose ten values are all exactly zero. Per-lane
// arithmetic is unchanged; only the pixel-to-thread mapping and the already
// arbitrary cross-warp accumulation order change.
#pragma once
#include "kernel_operator.h"
#include "simt_api/math_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "bwd_constants.h"
namespace NsCalcRenderBwdClipLastids {
// Macro to call BwdSimtPixel with gsAttr row fields.
#define BWD_PIX_CALL(S, PX, PY, VR, VG, VB, VD, ROW, BUF)                                                              \
    BwdSimtPixel<HasBg, HasVAlpha, HasAlphaMax, HasGradAbs>(                                                           \
        BUF, ROW, PX, PY, BUF[ROW + ATTR_CONIC_0], BUF[ROW + ATTR_CONIC_1], BUF[ROW + ATTR_CONIC_2],                   \
        BUF[ROW + ATTR_OPACITY], BUF[ROW + ATTR_COLOR_R], BUF[ROW + ATTR_COLOR_G], BUF[ROW + ATTR_COLOR_B],            \
        BUF[ROW + ATTR_DEPTH], VR, VG, VB, VD, S)

template <bool HasAlphaMax, bool HasGradAbs>
constexpr int ACC_STRIDE_FOR = NUM_GS_ATTRIBUTES + (HasAlphaMax ? 1 : 0) + (HasGradAbs ? 2 : 0);

// Per-pixel mutable state extracted from BwdSimtCompute to keep the function
// under the 50-line codecheck limit. All gradient accumulators and
// transmittance state for one pixel live here.
struct PixelState {
    int64_t lastRel;                  // lastIds relative to the current batch
    float vr, vg, vb, vd;             // pixel color/depth gradient seeds
    float px, py;                     // pixel coordinates
    float cumR, cumG, cumB, cumD;     // running cumsum of (alpha*trans*color)
    float vx, vy, vc0, vc1, vc2, vo;  // per-gaussian gradient outputs
    float r, g, b, d;                 // per-gaussian color/depth contribution
    float max_alpha;                  // per-gaussian max(alpha * T)
    float grad_abs_x, grad_abs_y;     // per-gaussian sum |dL/dx|, |dL/dy|
    bool valid;                       // pixel still active for this gaussian
    float vTbg, tFinal;               // bg_color path seeds (HasBg only)
    float vAlpha;                     // alpha 梯度种子（useVAlpha 时有效）
#if GS_BWD_TRANS_MUL
    float trans;                      // multiplicative reverse transmittance
#else
    float sum, err;                   // log-domain Kahan sum + compensation
#endif
};

// Read per-pixel UB state into PixelState.
template <bool HasBg, bool HasVAlpha>
__simt_callee__ __aicore__ inline void
InitPixelState(PixelState &s, int pix, __ubuf__ float *cumsumBufUb, __ubuf__ float *lastCumsumUb,
               __ubuf__ float *errorUb, __ubuf__ float *tFinalUb, __ubuf__ float *vAlphaUb, bool firstBatch)
{
    s = {};
    s.cumR = cumsumBufUb[CUMSUM_R_OFFSET+pix];
    s.cumG = cumsumBufUb[CUMSUM_G_OFFSET+pix];
    s.cumB = cumsumBufUb[CUMSUM_B_OFFSET+pix];
    s.cumD = cumsumBufUb[CUMSUM_D_OFFSET+pix];
#if GS_BWD_TRANS_MUL
    // Only the first batch reads the forward log-state; later batches
    // resume the multiplicative state written by WriteBackPixel.
    s.trans = firstBatch ? expf(lastCumsumUb[pix]) : lastCumsumUb[pix];
#else
    s.sum = lastCumsumUb[pix]; s.err = errorUb[pix];
#endif
    // 编译期开关：两路信号都关闭时整段消除，tFinal/vAlpha 不会被读取
    // （调用方在该情形传 nullptr，不会触发 fault 340）。
    if constexpr (HasBg || HasVAlpha) {
        if (tFinalUb != nullptr) {
            s.tFinal = tFinalUb[pix];
        }
    }
    if constexpr (HasVAlpha) {
        if (vAlphaUb != nullptr) {
            s.vAlpha = vAlphaUb[pix];
        }
    }
}

// Load per-pixel gradient seeds and coordinates from UB into PixelState.
template <bool HasBg>
__simt_callee__ __aicore__ inline void LoadPixelInputs(
    PixelState& s, int pix, __ubuf__ float* vColorDepthUb,
    __ubuf__ float* tileCoordXUb, __ubuf__ float* tileCoordYUb, __ubuf__ float* bgColorUb)
{
    s.vr = vColorDepthUb[VCOLOR_R_OFFSET + pix];
    s.vg = vColorDepthUb[VCOLOR_G_OFFSET + pix];
    s.vb = vColorDepthUb[VCOLOR_B_OFFSET + pix];
    s.vd = vColorDepthUb[VCOLOR_VDEPTH_OFFSET + pix];
    s.px = tileCoordXUb[pix];
    s.py = tileCoordYUb[pix];
    if constexpr (HasBg) {
        s.vTbg = bgColorUb[0] * s.vr + bgColorUb[1] * s.vg + bgColorUb[2] * s.vb;
    }
}

struct WarpYBand {
    float minY;
    float maxY;
};

// Precompute one gaussian's alpha >= 1/255 y-band [yLo, yHi] into padding cols [10, 11].
// Degenerate conics, non-positive opacity, or out-of-range/NaN/Inf inputs fall back to [-BAND_INF, BAND_INF].
__simt_callee__ __aicore__ inline void PrepareGaussianYBand(__ubuf__ float* row)
{
    const float bMeanX = row[ATTR_MEAN_X];
    const float bMeanY = row[ATTR_MEAN_Y];
    const float bC0 = row[ATTR_CONIC_0];
    const float bC1 = row[ATTR_CONIC_1];
    const float bC2 = row[ATTR_CONIC_2];
    const float bOp = row[ATTR_OPACITY];
    float bLo = -BAND_INF;
    float bHi = BAND_INF;
    const bool inRange = fabsf(bMeanX) <= BAND_COORD_LIMIT && fabsf(bMeanY) <= BAND_COORD_LIMIT &&
                         bC0 > 0.0f && bC0 <= BAND_COORD_LIMIT && bC2 > 0.0f && bC2 <= BAND_COORD_LIMIT &&
                         bOp > 0.0f && bOp < BAND_INF;
    if (inRange) {
        const float bAc = bC0 * bC2;
        const float bDet = bAc - bC1 * bC1;
        if (bDet > 0.0f && bDet >= bAc * BAND_MIN_DET_RATIO) {
            const float bQ = logf(ALPHA_THRESHOLD / bOp) - BAND_Q_MARGIN;
            if (bQ >= 0.0f) {
                bLo = BAND_INF;
                bHi = -BAND_INF;
            } else {
                const float bV = (-2.0f * bQ * bC0) / bDet;
                if (bV >= 0.0f) {
                    const float halfH = sqrtf(bV) * BAND_RADIUS_SCALE + BAND_Y_MARGIN;
                    const float lo = bMeanY - halfH;
                    const float hi = bMeanY + halfH;
                    if (lo == lo && hi == hi && lo <= hi) {
                        bLo = lo;
                        bHi = hi;
                    }
                }
            }
        }
    }
    row[ATTR_YBAND_LO] = bLo;
    row[ATTR_YBAND_HI] = bHi;
}

// Precompute y-bands for all gaussians in the batch (published by ClearBatchAccumulator's barrier).
template <int Threads>
__simt_callee__ __aicore__ inline void PrepareBatchYBand(__ubuf__ float* gsAttrBatchUb, int batchSize, int tid)
{
    for (int g = tid; g < batchSize; g += Threads) {
        PrepareGaussianYBand(gsAttrBatchUb + g * GS_ATTR_STRIDE);
    }
}

// Compute warp-uniform y-range across active lanes (lastRel >= 0) for one pixel slot.
// Any out-of-range/NaN active lane widens the range to [-BAND_INF, BAND_INF] (never skips).
__simt_callee__ __aicore__ inline WarpYBand ComputeWarpYBand(float px, float py, int64_t lastRel)
{
    const bool laneActive = lastRel >= 0;
    const bool laneBounded = !laneActive || (fabsf(px) <= BAND_COORD_LIMIT && fabsf(py) <= BAND_COORD_LIMIT);
    const bool bounded = !asc_any(static_cast<int>(!laneBounded));
    WarpYBand wb;
    if (bounded) {
        wb.minY = asc_reduce_min(laneActive ? py : BAND_INF);
        wb.maxY = asc_reduce_max(laneActive ? py : -BAND_INF);
    } else {
        wb.minY = -BAND_INF;
        wb.maxY = BAND_INF;
    }
    return wb;
}

__simt_callee__ __aicore__ inline bool AnySlotInYBand(
    const WarpYBand* warpYBand, int t, __ubuf__ const float* gsAttrBatchUb, bool* slotActive)
{
    const float2 band =
        *reinterpret_cast<__ubuf__ const float2*>(gsAttrBatchUb + t * GS_ATTR_STRIDE + ATTR_YBAND_LO);
    slotActive[0] = warpYBand[0].maxY >= band.x && warpYBand[0].minY <= band.y;
    slotActive[1] = warpYBand[1].maxY >= band.x && warpYBand[1].minY <= band.y;
    return slotActive[0] || slotActive[1];
}

// Write per-pixel state back to UB.
__simt_callee__ __aicore__ inline void WriteBackPixel(
    const PixelState& s, int pix,
    __ubuf__ float* lastCumsumUb, __ubuf__ float* errorUb,
    __ubuf__ float* cumsumBufUb)
{
#if GS_BWD_TRANS_MUL
    lastCumsumUb[pix] = s.trans;
#else
    lastCumsumUb[pix] = s.sum; errorUb[pix] = s.err;
#endif
    cumsumBufUb[CUMSUM_R_OFFSET+pix] = s.cumR;
    cumsumBufUb[CUMSUM_G_OFFSET+pix] = s.cumG;
    cumsumBufUb[CUMSUM_B_OFFSET+pix] = s.cumB;
    cumsumBufUb[CUMSUM_D_OFFSET+pix] = s.cumD;
}

// Per-pixel gradient computation for one gaussian row. Extracted to keep
// BwdSimtCompute under the 50-line codecheck limit.
template <bool HasBg, bool HasVAlpha, bool HasAlphaMax, bool HasGradAbs>
__simt_callee__ __aicore__ inline void BwdSimtPixel(__ubuf__ float *gsAttrBatchUb, int row, float px, float py,
                                                    float c0, float c1, float c2, float opacity, float cr, float cg,
                                                    float cb, float cd, float vr, float vg, float vb, float vd,
                                                    PixelState &s)
{
    const float dx = gsAttrBatchUb[row+ATTR_MEAN_X] - px;
    const float dy = gsAttrBatchUb[row+ATTR_MEAN_Y] - py;
    float weight = expf(-0.5f*(c0*dx*dx + 2.0f*c1*dx*dy + c2*dy*dy));
    const float raw = opacity * weight;
    const float alpha = fminf(ALPHA_UPPER_BOUND, raw);
    s.valid = alpha >= ALPHA_THRESHOLD;
    s.vx=0; s.vy=0; s.vc0=0; s.vc1=0; s.vc2=0; s.vo=0; s.r=0; s.g=0; s.b=0; s.d=0;
    if constexpr (HasAlphaMax) { s.max_alpha = 0; }
    if constexpr (HasGradAbs) { s.grad_abs_x = 0; s.grad_abs_y = 0; }
    if (s.valid) {
        const float oneMinus = 1.0f - alpha;
        const float inv = 1.0f / oneMinus;
#if GS_BWD_TRANS_MUL
        s.trans = s.trans * inv;
        const float transm = s.trans;
#else
        const float minus = logf(oneMinus) + s.err;
        const float next = s.sum - minus;
        s.err = (next - s.sum) + minus;
        s.sum = next;
        const float transm = expf(s.sum);
#endif
        const float at = alpha * transm;
        s.r=at*vr; s.g=at*vg; s.b=at*vb; s.d=at*vd;
        if constexpr (HasAlphaMax) { s.max_alpha = at; }
#if GS_BWD_VA_FACTOR
        const float dotp  = cr*vr + cg*vg + cb*vb + cd*vd;
        const float cdotp = s.cumR*vr + s.cumG*vg + s.cumB*vb + s.cumD*vd;
        float va = transm*dotp - cdotp*inv;
#else
        float va = (transm*cr-s.cumR/oneMinus)*vr
                 + (transm*cg-s.cumG/oneMinus)*vg
                 + (transm*cb-s.cumB/oneMinus)*vb
                 + (transm*cd-s.cumD/oneMinus)*vd;
#endif
        // alpha = 1 - T_K ⇒ ∂alpha/∂alpha_i = T_K / (1 - alpha_i)。
        // 编译期开关：HasVAlpha=false 时该支路完全不生成（非 mask 零开销）。
        if constexpr (HasVAlpha) {
            va += s.vAlpha * s.tFinal * inv;
        }
        if constexpr (HasBg) {
            va += -s.vTbg * s.tFinal * inv;
        }
        if (raw > ALPHA_UPPER_BOUND) { va=0.0f; weight=0.0f; }
        s.vo = va*weight;
        const float vw = -opacity*s.vo;
        s.vx = (c0*dx+c1*dy)*vw;
        s.vy = (c1*dx+c2*dy)*vw;
        if constexpr (HasGradAbs) { s.grad_abs_x = fabsf(s.vx); s.grad_abs_y = fabsf(s.vy); }
        s.vc0 = 0.5f*vw*dx*dx; s.vc1 = vw*dx*dy; s.vc2 = 0.5f*vw*dy*dy;
        s.cumR += at*cr; s.cumG += at*cg; s.cumB += at*cb; s.cumD += at*cd;
    }
}


// Merge one warp's ten lane-reduced partials of a (tile, gaussian) straight
// into the per-batch UB accumulator cell.  The ten lane reductions are warp
// broadcasts; instead of lane 0 issuing ten serialized UB atomics, lanes
// 0..9 each issue one atomic for their own attribute (a branchless select
// chain picks the lane's value), so the ten adds retire in parallel.  There is
// no staging slot and no later fold: the cell of a slot is complete once every
// warp has passed through here, which the pre-flush block barrier guarantees.
template <bool HasAlphaMax, bool HasGradAbs>
__simt_callee__ __aicore__ inline void MergeWarpPartials(
    __ubuf__ float *accUb, int slot, int laneId,
    float vx, float vy, float vc0, float vc1, float vc2,
    float vo, float r, float g, float b, float d,
    float max_alpha, float grad_abs_x, float grad_abs_y)
{
    constexpr int accStride = ACC_STRIDE_FOR<HasAlphaMax, HasGradAbs>;
    constexpr int alphaMaxSlot = NUM_GS_ATTRIBUTES;
    constexpr int gradAbsXSlot = HasAlphaMax ? (NUM_GS_ATTRIBUTES + 1) : NUM_GS_ATTRIBUTES;
    constexpr int gradAbsYSlot = gradAbsXSlot + 1;
    __ubuf__ float *cell = accUb + slot * accStride;
    const float rMeanX = asc_reduce_add(vx);
    const float rMeanY = asc_reduce_add(vy);
    const float rConic0 = asc_reduce_add(vc0);
    const float rConic1 = asc_reduce_add(vc1);
    const float rConic2 = asc_reduce_add(vc2);
    const float rOpac = asc_reduce_add(vo);
    const float rColR = asc_reduce_add(r);
    const float rColG = asc_reduce_add(g);
    const float rColB = asc_reduce_add(b);
    const float rColD = asc_reduce_add(d);
    float rMaxAlpha = 0.0f, rGradAbsX = 0.0f, rGradAbsY = 0.0f;
    if constexpr (HasAlphaMax) { rMaxAlpha = asc_reduce_max(max_alpha); }
    if constexpr (HasGradAbs) { rGradAbsX = asc_reduce_add(grad_abs_x); rGradAbsY = asc_reduce_add(grad_abs_y); }
    if (laneId < NUM_GS_ATTRIBUTES) {
        float acc = rMeanX;
        acc = (laneId == ATTR_MEAN_Y) ? rMeanY : acc;
        acc = (laneId == ATTR_CONIC_0) ? rConic0 : acc;
        acc = (laneId == ATTR_CONIC_1) ? rConic1 : acc;
        acc = (laneId == ATTR_CONIC_2) ? rConic2 : acc;
        acc = (laneId == ATTR_OPACITY) ? rOpac : acc;
        acc = (laneId == ATTR_COLOR_R) ? rColR : acc;
        acc = (laneId == ATTR_COLOR_G) ? rColG : acc;
        acc = (laneId == ATTR_COLOR_B) ? rColB : acc;
        acc = (laneId == ATTR_DEPTH) ? rColD : acc;
        asc_atomic_add(cell + laneId, acc);
    } else if constexpr (HasAlphaMax || HasGradAbs) {
        if constexpr (HasAlphaMax) {
            if (laneId == alphaMaxSlot) { asc_atomic_max(cell + laneId, rMaxAlpha); }
        }
        if constexpr (HasGradAbs) {
            if (laneId == gradAbsXSlot) { asc_atomic_add(cell + laneId, rGradAbsX); }
            else if (laneId == gradAbsYSlot) { asc_atomic_add(cell + laneId, rGradAbsY); }
        }
    }
}


// Combine the two pixels in their original order before the warp reduction.
// Keep the first assignment separate to preserve signed-zero behavior.
template <bool HasAlphaMax, bool HasGradAbs>
__simt_callee__ __aicore__ inline void AccumulatePixelGradient(
    PixelState& partial, const PixelState& pixel, bool firstPixel)
{
    if (firstPixel) {
        partial.vx = pixel.vx;
        partial.vy = pixel.vy;
        partial.vc0 = pixel.vc0;
        partial.vc1 = pixel.vc1;
        partial.vc2 = pixel.vc2;
        partial.vo = pixel.vo;
        partial.r = pixel.r;
        partial.g = pixel.g;
        partial.b = pixel.b;
        partial.d = pixel.d;
        if constexpr (HasAlphaMax) { partial.max_alpha = pixel.max_alpha; }
        if constexpr (HasGradAbs) { partial.grad_abs_x = pixel.grad_abs_x; partial.grad_abs_y = pixel.grad_abs_y; }
    } else {
        partial.vx += pixel.vx;
        partial.vy += pixel.vy;
        partial.vc0 += pixel.vc0;
        partial.vc1 += pixel.vc1;
        partial.vc2 += pixel.vc2;
        partial.vo += pixel.vo;
        partial.r += pixel.r;
        partial.g += pixel.g;
        partial.b += pixel.b;
        partial.d += pixel.d;
        if constexpr (HasAlphaMax) {
            if (pixel.max_alpha > partial.max_alpha) { partial.max_alpha = pixel.max_alpha; }
        }
        if constexpr (HasGradAbs) { partial.grad_abs_x += pixel.grad_abs_x; partial.grad_abs_y += pixel.grad_abs_y; }
    }
}

// All warp votes stay outside the per-lane validity branches.
template <bool HasBg, bool HasVAlpha, bool HasAlphaMax, bool HasGradAbs>
__simt_callee__ __aicore__ inline bool ComputePixelGradients(PixelState *pixels, const bool *slotActive, int t,
                                                             __ubuf__ float *gsAttrBatchUb, PixelState &partial)
{
    bool contributed = false;
    const int row = t * GS_ATTR_STRIDE;
#pragma unroll 2
    for (int p = 0; p < PIXEL_PER_THREAD; ++p) {
        if (!slotActive[p]) {
            continue;
        }
        auto& pixel = pixels[p];
        pixel.valid = t <= pixel.lastRel;
        if (pixel.valid) {
            BWD_PIX_CALL(pixel, pixel.px, pixel.py, pixel.vr, pixel.vg, pixel.vb, pixel.vd, row, gsAttrBatchUb);
            if (pixel.valid) {
                AccumulatePixelGradient<HasAlphaMax, HasGradAbs>(partial, pixel, p == 0);
            }
        }
        // The short-circuit condition is uniform across the warp.
        contributed = contributed || asc_any(static_cast<int>(pixel.valid));
    }
    return contributed;
}

template <bool HasBg, bool HasVAlpha, bool HasAlphaMax, bool HasGradAbs>
__simt_callee__ __aicore__ inline void ProcessBatchGaussians(
    PixelState* pixels, const WarpYBand* warpYBand,
    __ubuf__ float* gsAttrBatchUb, __ubuf__ float* accUb, int batchSize, int lane)
{
    for (int t = batchSize - 1; t >= 0; --t) {
        bool slotActive[PIXEL_PER_THREAD];
        if (!AnySlotInYBand(warpYBand, t, gsAttrBatchUb, slotActive)) {
            continue;
        }
        PixelState partial = {};
        if (ComputePixelGradients<HasBg, HasVAlpha, HasAlphaMax, HasGradAbs>(
                pixels, slotActive, t, gsAttrBatchUb, partial)) {
            MergeWarpPartials<HasAlphaMax, HasGradAbs>(
                accUb, batchSize - 1 - t, lane,
                partial.vx, partial.vy, partial.vc0, partial.vc1, partial.vc2,
                partial.vo, partial.r, partial.g, partial.b, partial.d,
                partial.max_alpha, partial.grad_abs_x, partial.grad_abs_y);
        }
    }
}

// Clear only the live batch slots, then publish them to all SIMT threads.
template <int Threads, bool HasAlphaMax, bool HasGradAbs>
__simt_callee__ __aicore__ inline void ClearBatchAccumulator(
    __ubuf__ float* accUb, int batchSize, int tid)
{
    constexpr int accStride = ACC_STRIDE_FOR<HasAlphaMax, HasGradAbs>;
    for (int i = tid; i < batchSize * accStride; i += Threads) {
        accUb[i] = 0.0f;
    }
    asc_threadfence_block();
    asc_syncthreads();
}

// Scatter the completed UB batch to GM. Each warp handles separate slots;
// lanes 0..9 issue one atomic each, and entirely zero slots are skipped.
template <bool HasAlphaMax, bool HasGradAbs>
__simt_callee__ __aicore__ inline void ScatterGradient(
    __gm__ float* vGsGm, __ubuf__ float* accUb, __ubuf__ int64_t* gsIdsBatchUb,
    int batchSize, int lane, int warp,
    __gm__ float* alphaMaxGm, __gm__ float* gradAbsGm, int nGauss)
{
    constexpr int accStride = ACC_STRIDE_FOR<HasAlphaMax, HasGradAbs>;
    constexpr int alphaMaxSlot = NUM_GS_ATTRIBUTES;
    constexpr int gradAbsXSlot = HasAlphaMax ? (NUM_GS_ATTRIBUTES + 1) : NUM_GS_ATTRIBUTES;
    constexpr int gradAbsYSlot = gradAbsXSlot + 1;
    for (int s = warp; s < batchSize; s += VF_WARPS) {
        float val = 0.0f;
        bool nonzero = false;
        if (lane < accStride) {
            val = accUb[s * accStride + lane];
            nonzero = (val != 0.0f);
        }
        if (asc_any(static_cast<int>(nonzero))) {
            if (lane < NUM_GS_ATTRIBUTES) {
                uint64_t rowAddr =
                    static_cast<uint64_t>(gsIdsBatchUb[batchSize - 1 - s]) * NUM_GS_ATTRIBUTES;
                asc_atomic_add(vGsGm + rowAddr + lane, val);
            } else if constexpr (HasAlphaMax || HasGradAbs) {
                if (lane < accStride) {
                    const uint64_t gid = static_cast<uint64_t>(gsIdsBatchUb[batchSize - 1 - s]);
                    if constexpr (HasAlphaMax) {
                        if (lane == alphaMaxSlot) { asc_atomic_max(alphaMaxGm + gid, val); }
                    }
                    if constexpr (HasGradAbs) {
                        if (lane == gradAbsXSlot) { asc_atomic_add(gradAbsGm + gid, val); }
                        else if (lane == gradAbsYSlot) { asc_atomic_add(gradAbsGm + nGauss + gid, val); }
                    }
                }
            }
        }
    }
}

// Specialize the launch bound as well as the launch dimension. UB channel
// strides remain THREAD_NUM in both variants; they are not blockDim strides.
// bg_color 特性：bgColorUb 为前向叠加过的同一份背景色 [3]，
// HasBg=false 时整条背景色梯度路径不执行（输出与改动前逐位一致）。
// HasAlphaMax / HasGradAbs 为编译期独立开关，关闭对应信号时其计算、归约、
// UB 槽位与原子写完全消除，保持零开销。
template <int Threads, bool HasBg, bool HasVAlpha, bool HasAlphaMax, bool HasGradAbs>
__simt_vf__ __aicore__ __launch_bounds__(Threads) inline void BwdSimtCompute(
    __ubuf__ float *tileCoordXUb, __ubuf__ float *tileCoordYUb, __ubuf__ float *gsAttrBatchUb,
    __ubuf__ float *vColorDepthUb, __ubuf__ float *lastCumsumUb, __ubuf__ float *errorUb, __ubuf__ float *cumsumBufUb,
    __ubuf__ int32_t *lastIdsUb, __ubuf__ int64_t *scalarParamsUb, __ubuf__ int64_t *gsIdsBatchUb,
    __ubuf__ float *accUb, __gm__ float *vGsGm, __gm__ float *alphaMaxGm, __gm__ float *gradAbsGm,
    __ubuf__ float *bgColorUb, __ubuf__ float *tFinalUb, __ubuf__ float *vAlphaUb)
{
    const int tid = static_cast<int>(AscendC::Simt::GetThreadIdx());
    const int lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int64_t batchStart = scalarParamsUb[SCALAR_BATCH_START];
    const int batchSize = static_cast<int>(scalarParamsUb[SCALAR_BATCH_SIZE]);
    int nGauss = 0;
    if constexpr (HasGradAbs) {
        nGauss = static_cast<int>(scalarParamsUb[SCALAR_NGAUSS]);
    }
    const bool firstBatch = scalarParamsUb[SCALAR_FIRST_BATCH] != 0;
    static_assert(PIXEL_PER_THREAD == 2, "BwdSimtCompute assumes 2 pixels per thread");
    PixelState pixels[PIXEL_PER_THREAD];
    WarpYBand warpYBand[PIXEL_PER_THREAD];
#pragma unroll 2
    for (int p = 0; p < PIXEL_PER_THREAD; ++p) {
        const int pix = tid + p * Threads;
        auto& pixel = pixels[p];
        InitPixelState<HasBg, HasVAlpha>(pixel, pix, cumsumBufUb, lastCumsumUb, errorUb, tFinalUb, vAlphaUb,
                                         firstBatch);
        pixel.lastRel = static_cast<int64_t>(lastIdsUb[pix]) - batchStart;
        LoadPixelInputs<HasBg>(pixel, pix, vColorDepthUb, tileCoordXUb, tileCoordYUb, bgColorUb);
        warpYBand[p] = ComputeWarpYBand(pixel.px, pixel.py, pixel.lastRel);
    }
    PrepareBatchYBand<Threads>(gsAttrBatchUb, batchSize, tid);
    ClearBatchAccumulator<Threads, HasAlphaMax, HasGradAbs>(accUb, batchSize, tid);
    ProcessBatchGaussians<HasBg, HasVAlpha, HasAlphaMax, HasGradAbs>(
        pixels, warpYBand, gsAttrBatchUb, accUb, batchSize, lane);
    asc_threadfence_block();
    asc_syncthreads(); // UB atomics complete before the GM scatter.
    ScatterGradient<HasAlphaMax, HasGradAbs>(vGsGm, accUb, gsIdsBatchUb, batchSize, lane, warp,
                                             alphaMaxGm, gradAbsGm, nGauss);
#pragma unroll 2
    for (int p = 0; p < PIXEL_PER_THREAD; ++p) {
        WriteBackPixel(pixels[p], tid + p * Threads, lastCumsumUb, errorUb, cumsumBufUb);
    }
    asc_threadfence_block();
}
} // namespace NsCalcRenderBwdClipLastids
