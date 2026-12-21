/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// kernels/calc_render_bwd_clip_last_ids/op_kernel/arch35/bwd_constants.h
// =============================================================================
//
// ROLE: Compile-time constants for CalcRenderBwdClipLastids (SIMT, arch35 / Ascend950).
//
//   Single source of truth: docs/calc_render_bwd_clip_last_ids/REQUIREMENTS.md §5.6.3
//   (客户实现要求文档 §5.6 常数契约) — shared by the SIMD host orchestrator
//   (calc_render_bwd_clip_last_ids_apt.cpp) and the SIMT VF compute body
//   (bwd_simt_vf.h). Numerical thresholds are compile-time constants by design
//   (Kernel.md §9.2: 禁止写入 TilingData / 以 tilingKey 切换).
//
//   UB partition offsets and allocation size are derived below. All partition
//   starts are 32B-aligned; scalarParams is 6 x int64, and gsAttr rows are
//   padded to a fixed 16-float (64B) stride.
// =============================================================================

#pragma once

#include <cstdint>

namespace NsCalcRenderBwdClipLastids {

// ---------------------------------------------------------------------------
// Thread / batch layout (REQUIREMENTS §5.6.3)
// ---------------------------------------------------------------------------
constexpr int THREAD_NUM = 1024; // per-tile pixel capacity (calPixel_ = min(nPixel, 1024))
constexpr int PIXEL_PER_THREAD = 2; // pixels owned by one SIMT thread (tid, tid + VF_THREADS)
constexpr int VF_THREADS = THREAD_NUM / PIXEL_PER_THREAD; // SIMT VF launch width (512)
constexpr int WARP_SIZE = 32;
constexpr int VF_WARPS = VF_THREADS / WARP_SIZE; // warps actually launched (16)
constexpr int KERNEL_GS_PER_BATCH = 512;   // gaussians per reverse batch (gsAttrBatch/gsIdsBatch capacity)
constexpr int MAX_TILE_SIZE = 32;          // calPixel = min(nPixel, MAX_TILE_SIZE^2)
constexpr int MIN_DATACOPY_LEN = 16;       // gsAttr row copy length in floats (64B aligned)

// gs packed attribute column order: [N, 10]
constexpr int NUM_GS_ATTRIBUTES = 10;
constexpr int GS_ATTR_STRIDE = 16;         // 10 valid cols + 6 padding floats (64B aligned copy)
constexpr int ATTR_MEAN_X = 0;
constexpr int ATTR_MEAN_Y = 1;
constexpr int ATTR_CONIC_0 = 2;
constexpr int ATTR_CONIC_1 = 3;
constexpr int ATTR_CONIC_2 = 4;
constexpr int ATTR_OPACITY = 5;
constexpr int ATTR_COLOR_R = 6;
constexpr int ATTR_COLOR_G = 7;
constexpr int ATTR_COLOR_B = 8;
constexpr int ATTR_DEPTH = 9;

// vColorDepthUb / cumsumBufUb RGBD contiguous channel offsets (floats)
constexpr int VCOLOR_R_OFFSET = 0;
constexpr int VCOLOR_G_OFFSET = 1024;
constexpr int VCOLOR_B_OFFSET = 2048;
constexpr int VCOLOR_VDEPTH_OFFSET = 3072;
constexpr int CUMSUM_R_OFFSET = 0;
constexpr int CUMSUM_G_OFFSET = 1024;
constexpr int CUMSUM_B_OFFSET = 2048;
constexpr int CUMSUM_D_OFFSET = 3072;

// scalarParamsUb 6 x int64 slots (REQUIREMENTS §5.6.2: prevOffset/currOffset/
// batchSize/batchStart/nGauss, plus firstBatch for trans-mul initialization;
// prevOffset/currOffset/nGauss defensive, VJP unused)
constexpr int SCALAR_PREV_OFFSET = 0;
constexpr int SCALAR_CURR_OFFSET = 1;
constexpr int SCALAR_BATCH_SIZE = 2;
constexpr int SCALAR_BATCH_START = 3;
constexpr int SCALAR_NGAUSS = 4;
constexpr int SCALAR_FIRST_BATCH = 5;   // BWD trans-mul: 1 = first batch of this tile (init trans from expf(logT))
constexpr int SCALAR_PARAMS_COUNT = 6;

// ---------------------------------------------------------------------------
// Numerical thresholds (Kernel.md §9.2 — compile-time only, never in TilingData)
// ---------------------------------------------------------------------------
constexpr float ALPHA_THRESHOLD = 1.0f / 255.0f;      // per-pixel valid lower bound
constexpr float ALPHA_UPPER_BOUND = 0.999f;           // alpha clip upper bound (1-alpha >= 1e-3)
constexpr float PER_PIXEL_DONE_THRESHOLD = 1e-4f;     // reserved (FWD done semantics; BWD unused)

constexpr int LAST_IDS_UB_FLOATS = 1024;              // lastIdsUb capacity (int32 x 1024)

// ---------------------------------------------------------------------------
// Y-band (y-projection of alpha >= 1/255 ellipse) fast skip:
//   gsAttrBatchUb rows have 16-float stride (cols [0,10) valid, [10,16) padding).
//   Reuse padding cols [10,11] for [yLo, yHi] precomputed once per batch:
//   alpha >= 1/255 <=> op * exp(quad) >= 1/255 <=> quad >= Q = ln((1/255) / op);
//   quad = -0.5 * d^T C d >= Q <=> d^T C d <= -2Q => |dy| <= sqrt(-2Q * c0 / det),
//   where det = c0 * c2 - c1^2.
//   If a warp's active pixel y-range [minY, maxY] is disjoint from [yLo, yHi],
//   all active pixels in that warp have alpha < 1/255 and can be skipped uniformly.
// ---------------------------------------------------------------------------
constexpr int ATTR_YBAND_LO = 10;             // y-band lower bound (reuses padding col 10)
constexpr int ATTR_YBAND_HI = 11;             // y-band upper bound (reuses padding col 11)
constexpr float BAND_Q_MARGIN = 1.0e-3f;      // log-domain safety margin (conservative, never false-skip)
constexpr float BAND_Y_MARGIN = 1.0e-3f;      // y-projection additive safety margin for fp32 rounding
constexpr float BAND_RADIUS_SCALE = 1.005f;   // multiplicative safety factor against det cancellation
constexpr float BAND_MIN_DET_RATIO = 1.0e-4f; // minimum det/(c0*c2) ratio for safe fp32 band bound
constexpr float BAND_COORD_LIMIT = 1048576.0f; // finite screen/conic bound preventing quadratic Inf/NaN
constexpr float BAND_INF = 1.0e30f;           // sentinel bound ("do not skip" / empty-band sentinel)
static_assert(ATTR_YBAND_HI < GS_ATTR_STRIDE, "Y-band slots must fit in GS_ATTR_STRIDE");

// ---------------------------------------------------------------------------
// GS_BWD_VA_FACTOR switch (compile-time; default ON, revertible/comparable).
// When 1: factor the per-(pixel,gaussian) vGs 'va' so the four per-channel
// divisions cumX/oneMinus become one reciprocal inv=1/oneMinus plus multiplies:
//   va = trans*(cr*vr+cg*vg+cb*vb+cd*vd) - inv*(cumR*vr+cumG*vg+cumB*vb+cumD*vd)
// Mathematically identical (tiny fp reassociation). Flip to 0 and rebuild to
// compare/revert; 0 restores the original exact division form.
// ---------------------------------------------------------------------------
#ifndef GS_BWD_VA_FACTOR
#define GS_BWD_VA_FACTOR 1
#endif

// ---------------------------------------------------------------------------
// GS_BWD_TRANS_MUL switch (compile-time; default OFF).
// The reverse loop currently reconstructs the log-transmittance
//   sum -= log(1 - alpha); trans = expf(sum)
// per (pixel,gaussian) pair (two transcendentals). Because the forward step is
// the multiplicative tPrev*(1-alpha), the reverse step is exactly
//   trans /= (1-alpha) = trans * (1/(1-alpha))
// so we can carry `trans` multiplicatively and drop both logf and expf(sum)
// per pair (keeping only expf(quad) for the weight). One expf per thread per
// tile initializes trans = expf(lastCumsum). fp reassociation only; the Kahan
// log-domain error term is not used in this mode. Flip to 1 and rebuild
// to enable the multiplicative form.
// ---------------------------------------------------------------------------
#ifndef GS_BWD_TRANS_MUL
#define GS_BWD_TRANS_MUL 0
#endif

// ---------------------------------------------------------------------------
// Per-batch UB-atomic accumulator: accUb[batchSlot][attribute]
// ---------------------------------------------------------------------------
constexpr int NUM_SIGNAL_ATTRIBUTES = 3; // alphaMax, gradAbsX, gradAbsY
constexpr int ACC_STRIDE = NUM_GS_ATTRIBUTES + NUM_SIGNAL_ATTRIBUTES; // 13
constexpr int ATTR_ALPHA_MAX = NUM_GS_ATTRIBUTES;     // 10
constexpr int ATTR_GRAD_ABS_X = NUM_GS_ATTRIBUTES + 1; // 11
constexpr int ATTR_GRAD_ABS_Y = NUM_GS_ATTRIBUTES + 2; // 12
constexpr int ACC_UBAT_FLOATS = KERNEL_GS_PER_BATCH * ACC_STRIDE; // K*13 floats (K=512 -> 6,656 floats = 26KB)

// Single-buffer layout in float-sized slots. The int32/int64 partitions use
// the same arena through ReinterpretCast; each partition starts on 32B.
constexpr int AlignUbOffset(int offset)
{
    return (offset + (32 / sizeof(float)) - 1) & ~((32 / sizeof(float)) - 1);
}

struct BwdUbLayout {
    static constexpr int TILE_COORD_X = 0;
    static constexpr int TILE_COORD_Y = AlignUbOffset(TILE_COORD_X + THREAD_NUM);
    static constexpr int VCOLOR_DEPTH = AlignUbOffset(TILE_COORD_Y + THREAD_NUM);
    static constexpr int LAST_CUMSUM = AlignUbOffset(VCOLOR_DEPTH + 4 * THREAD_NUM);
    static constexpr int ERROR = AlignUbOffset(LAST_CUMSUM + THREAD_NUM);
    static constexpr int CUMSUM = AlignUbOffset(ERROR + THREAD_NUM);
    static constexpr int LAST_IDS = AlignUbOffset(CUMSUM + 4 * THREAD_NUM);
    static constexpr int SCALAR_PARAMS = AlignUbOffset(LAST_IDS + LAST_IDS_UB_FLOATS);
    static constexpr int GS_ATTR_BATCH =
        AlignUbOffset(SCALAR_PARAMS + SCALAR_PARAMS_COUNT * sizeof(int64_t) / sizeof(float));
    static constexpr int GS_IDS_BATCH = AlignUbOffset(GS_ATTR_BATCH + KERNEL_GS_PER_BATCH * GS_ATTR_STRIDE);
    static constexpr int TMP_REDUCE =
        AlignUbOffset(GS_IDS_BATCH + KERNEL_GS_PER_BATCH * sizeof(int64_t) / sizeof(float));
    static constexpr int MAX_LAST_IDS = AlignUbOffset(TMP_REDUCE + LAST_IDS_UB_FLOATS);
    static constexpr int BG_COLOR = AlignUbOffset(MAX_LAST_IDS + 8);
    static constexpr int T_FINAL = AlignUbOffset(BG_COLOR + 8);
    static constexpr int ACCUMULATOR = AlignUbOffset(T_FINAL + THREAD_NUM);
    static constexpr int BUFFER_BYTES = AlignUbOffset(ACCUMULATOR + ACC_UBAT_FLOATS) * sizeof(float);
};

} // namespace NsCalcRenderBwdClipLastids
