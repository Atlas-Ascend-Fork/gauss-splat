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
// flash_gaussian_build_mask_package/op_kernel/arch35/flash_gaussian_build_mask_tiling_struct.h
// =============================================================================
//
// ROLE: TilingData structs shared between host-side tiling and device-side
//   kernel for the FlashGaussianBuildMask operator on arch35 (Ascend 950).
//   Per docs/flash_gaussian_build_mask/design/TilingData.md this operator has
//   TWO independent TilingData structs (Reduction-paradigm hard constraint:
//   the empty short-circuit template must NOT reuse the main struct):
//   - FlashGaussianBuildMaskTilingData       — normal main template (tilingKey=0):
//       flat (b,c)×tile task-space multicore split + UB gaussian batching
//   - FlashGaussianBuildMaskEmptyTilingData  — empty short-circuit template
//       (tilingKey=1): tile_sum zero-fill split
//   plus the gather_mask slot-structure constant GATHER_NUM_SLOTS.
//
//   The structs are populated by the host-side tiling function
//   (op_host/arch35/flash_gaussian_build_mask_tiling_arch35.cpp) and read by
//   the device-side kernel templates. Both sides see the same struct layout.
//
//   Memory layout note: the structs must stay trivially copyable (scalar
//   fields only, no pointers / virtual methods) because they are serialised
//   into a raw byte buffer passed from host to device via global memory
//   (GET_TILING_DATA_WITH_STRUCT / GetTilingData<T>).
//
// CONTENTS:
//   - GATHER_NUM_SLOTS = 12  (tile-row bucket slot count in user workspace)
//   - FlashGaussianBuildMaskTilingData        (normal, 15 fields)
//   - FlashGaussianBuildMaskEmptyTilingData   (empty, 6 fields)
//
// FIELD UNITS:
//   - Split/scale fields (taskTotal, taskNumPerScore, ..., gaussNumPerLoop,
//     fillTotal, ...) are ELEMENT COUNTS, not bytes and not bits.
//   - numScore / numLcore / blockDim are CORE COUNTS.
//   - imageWidth / imageHeight / tileSize are pixel-domain float attributes.
//   - ubTotalSize is BYTES (platform GetCoreMemSize(UB)).
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : FlashGaussianBuildMask   — struct name prefix
//   snake_case   : flash_gaussian_build_mask  — filename
//   UPPER_SNAKE  : FLASH_GAUSSIAN_BUILD_MASK  — (not directly used here)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   FlashGaussianBuildMaskTilingData → FooBarTilingData
//   FlashGaussianBuildMaskEmptyTilingData → FooBarEmptyTilingData
//   GATHER_NUM_SLOTS → rename only if the output slot layout changes
//   flash_gaussian_build_mask_tiling_struct → foo_bar_tiling_struct (filename)
//   arch35 → appropriate arch directory for target hardware
//
// =============================================================================

#pragma once

#include <cstdint>

// ---------------------------------------------------------------------------
// User Workspace 分桶布局共享常量（Host 分配与 Kernel 寻址共用）
//   User Workspace 由 3 段连续的 32B 对齐区域组成（BUCKET_ALIGN_ELEMS = 8 个 float）：
//   1. tile 行分桶数据区：[totalBucketRows, 12, laneStride]
//      每行 bucket 存 12 路属性（means2d×2、opacity(w2)、conics×3、depths、rect×4、gaussIndex），
//      其中 laneStride = Ceil8(gaussNum) + blockDim * 8。
//   2. 每核行计数表 coreRowCount：[blockDim, Ceil8(totalBucketRows)]
//      记录每个核在每个 (view, tileRow) bucket 中命中的 8 对齐高斯数。
//   3. bucket 写偏移与总长表 bucketOffset：[totalBucketRows, Ceil8(blockDim + 1)]
//      每行前 blockDim 项为各核的 bucket 内写起点 W，下标 blockDim 处存 bucket 总长 L。
// ---------------------------------------------------------------------------
constexpr uint32_t GATHER_NUM_SLOTS = 12;
constexpr uint32_t BUCKET_ALIGN_ELEMS = 8;

// ---------------------------------------------------------------------------
// UB 预算常量（Host ComputeGaussNumPerLoop 与 Kernel InitBuffer 共享单一真源）
//   - 按批缩放的 fp32 lane（共 24 路 = 96 B/高斯）：
//       Input(11) + Mask(1) + Compute(11) + GatherIndex(1)
//   - O(1) 固定容量 buffer（与 view 数 B*C 和 tile 行数 Rq 无关，共 3584 B）：
//       1) TILE_SUM_BUF_ELEMS (512 × 4B = 2048 B)：
//          Phase B 输出 tile_sum 的 UB 攒批写回 buffer 容量（int32 元素数）。核每处理完一个
//          tile 先将命中高斯数暂存至 TileSumTensor，攒满 512 个连续任务或到本核任务段末
//          再一次性批量写回 GM，合并小粒度写请求且 buffer 大小不随总任务数增长。
//       2) COUNT_ACC_ROW_CAP (384 × 4B = 1536 B)：
//          Phase A1/A3 单 view tile 行滑动窗口 buffer CountAcc 的最大行数（float 元素数）。
//          Phase A1 用于累加当前行窗内各 tile 行命中的 8 对齐高斯数，Phase A3 用于维护
//          当前行窗内各 tile 行 bucket 的写入偏移 cursor；当 Rq > 384 时按 384 行分窗滑动处理，
//          使 UB 占用不随 B*C 或 Rq 增长（常规 tile_size=16 下单窗即可覆盖约 6128 像素高图像）。
//   - Host 侧动态下限：AlignUp(aivCoreNum * 8, 64)，保证 PhaseA2 中读区
//       ComputingTensor[0..blockDim*8) 与写区
//       ComputingTensor[gaussNumPerLoop..gaussNumPerLoop+bucketOffsetRowStride)
//       互不重叠且不越界。
// ---------------------------------------------------------------------------
constexpr uint32_t INPUT_BUFFER_NUM = 11;   // 输入属性与 bbox lane 数（7 路属性 + 4 路 bbox）
constexpr uint32_t COMPUTE_BUFFER_NUM = 11; // 压缩输出与中间计算/表搬运复用 lane 数
constexpr uint32_t INPUT_GROUP_NUM = 2;     // 优化点4(issue#100): Phase B bucket 输入双缓冲组数
constexpr uint32_t UB_GAUSS_LANE_NUM =
    INPUT_BUFFER_NUM * INPUT_GROUP_NUM + 1 + COMPUTE_BUFFER_NUM + INPUT_GROUP_NUM; // 36 路按批缩放 lane
constexpr uint32_t TILE_SUM_BUF_ELEMS = 512; // Phase B tile_sum 攒批写回 buffer 容量（512 个 int32 = 2048 B）
constexpr uint32_t COUNT_ACC_ROW_CAP = 384; // Phase A1/A3 tile 行滑动窗口 buffer 容量（单窗最多 384 行 = 1536 B）
constexpr uint32_t FIXED_UB_BYTES = TILE_SUM_BUF_ELEMS * sizeof(int32_t) + COUNT_ACC_ROW_CAP * sizeof(float);

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskTilingData — normal main template (tilingKey=0)
//
// Flat (b,c)×tile task-space multicore split + UB gaussian batching.
// Filled by the host tiling function when the empty-tensor condition does
// NOT hold (B > 0 && C > 0 && N > 0, BranchRoute.md §2), then dispatched to
// the normal kernel template via SetTilingKey(GET_TPL_TILING_KEY(0)).
//
// Fields (units in comments; element counts unless stated otherwise):
//   taskTotal        — flat task total = batchSize·cameraNum·numTile
//   taskNumPerScore  — short-core task count = taskTotal / blockDim (floor)
//   taskNumPerLcore  — long-core task count = taskNumPerScore + 1
//   numScore         — short-core count = blockDim − (taskTotal % blockDim)
//   numLcore         — long-core count = taskTotal % blockDim (remainder
//                      cores take the long-core size)
//   blockDim         — actual participating core count =
//                      min(aivCoreNum, max(taskTotal, views·ceil(N/GPL), views·Rq)),
//                      so Phase A stays parallel even when taskTotal < aivCoreNum
//                      (short cores take taskNumPerScore = 0 in Phase B)
//   batchSize        — B (means2d.shape[0])
//   cameraNum        — C (means2d.shape[1])
//   numTile          — tile total (tile_grid.shape[0]); task-decode divisor:
//                      bcIdx = task / numTile, tIdx = task % numTile
//   gaussNum         — N: gaussian-axis length (consistent across inputs;
//                      gather_mask row length = gaussNum)
//   gaussNumPerLoop  — gaussians per core per batch = UB budget / per-gaussian
//                      slot byte cost, aligned down to 64
//   imageWidth       — W (pixels, Float attribute, passed through as fp32)
//   imageHeight      — H (pixels, Float attribute, passed through as fp32)
//   tileSize         — ts (Int attribute read then cast to fp32 for the
//                      floating-point boundary arithmetic)
//   ubTotalSize      — platform GetCoreMemSize(UB) in BYTES (A5 ≈ 248KB
//                      magnitude; kernel uses it for checks/logging only)
// ---------------------------------------------------------------------------
struct FlashGaussianBuildMaskTilingData {
    // ─── flat task-space multicore split (taskTotal = B·C·numTile,
    //      view-major continuous dispatch + long/short core balancing) ───
    uint32_t taskTotal;       // 扁平任务总数 = batchSize·cameraNum·numTile（元素数/任务数）
    uint32_t taskNumPerScore; // 短核 Phase B 任务数 = taskTotal / blockDim（blockDim > taskTotal 时为 0）
    uint32_t taskNumPerLcore; // 长核 Phase B 任务数 = taskNumPerScore + 1
    uint32_t numScore;        // 短核数（核数）= blockDim − (taskTotal % blockDim)
    uint32_t numLcore;        // 长核数（核数）= taskTotal % blockDim（余数核取长核）
    uint32_t blockDim;        // 实际参与核数（综合 Phase A/B 最大并行度，≤ aivCoreNum）
    // ─── scale parameters (GM layout & task decode; element counts) ───
    uint32_t batchSize; // B（means2d.shape[0]）
    uint32_t cameraNum; // C（means2d.shape[1]）
    uint32_t numTile; // tile 总数（tile_grid.shape[0]）；任务解码除数：bcIdx = task / numTile、tIdx = task % numTile
    uint32_t gaussNum; // N：高斯轴长度（跨输入末维一致；gather_mask 行长 = gaussNum）
    // ─── UB batching & bucket layout (element / row counts) ───
    uint32_t gaussNumPerLoop; // 单核单批处理的高斯数（元素数）= AlignDown((ubBudget - FIXED_UB_BYTES) / 96, 64)
    uint32_t bucketRows; // 单 view tile 行 bucket 数 Rq = floor((H + ts - 1) / ts) + 1（host 与 kernel 共享）
    // ─── attributes (fp32 pass-through, pixel domain) ───
    float imageWidth;  // W（像素，Float 属性）
    float imageHeight; // H（像素，Float 属性）
    float tileSize;    // ts（Int 属性读取后转 fp32 参与浮点边界运算）
    float bbox_mult2; // FastGS紧凑盒预乘系数（host 侧算好 2×bbox_mult；w2 = bbox_mult2·ln(256·op)，2.0 = 原行为）
    // ─── platform (check/log only) ───
    uint64_t ubTotalSize; // platform GetCoreMemSize(UB) 字节（A5 = 248KB 量级，kernel 不参与计算）
};

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskEmptyTilingData — empty short-circuit template
// (tilingKey=1)
//
// tile_sum zero-fill task split. Filled by the host tiling function when the
// empty-tensor condition holds (B == 0 || C == 0 || N == 0, BranchRoute.md
// §2), then dispatched to the empty kernel template via
// SetTilingKey(GET_TPL_TILING_KEY(1)). Reduction-paradigm hard constraint:
// independent struct, never aliases the normal struct.
//
// Fields (element counts unless stated otherwise):
//   fillTotal       — tile_sum element total = batchSize·cameraNum·numTile
//                     (int32 elements; fillTotal = 0 when B·C = 0 → all
//                     cores early-exit)
//   fillNumPerScore — short-core fill element count = fillTotal / blockDim
//   fillNumPerLcore — long-core fill element count = fillNumPerScore + 1
//   numScore        — short-core count (cores)
//   numLcore        — long-core count (cores)
//   blockDim        — actual participating core count (cores; set to 1 when
//                     fillTotal = 0, the single in-ring core early-exits)
// ---------------------------------------------------------------------------
struct FlashGaussianBuildMaskEmptyTilingData {
    // ─── zero-fill task split (fillTotal = B·C·numTile int32 elements;
    //      B·C = 0 → fillTotal = 0, all cores early-exit) ───
    uint32_t fillTotal;       // tile_sum 元素总数 = batchSize·cameraNum·numTile（元素数）
    uint32_t fillNumPerScore; // 短核填充元素数（元素数）= fillTotal / blockDim（floor）
    uint32_t fillNumPerLcore; // 长核填充元素数（元素数）= fillNumPerScore + 1
    uint32_t numScore;        // 短核数（核数）
    uint32_t numLcore;        // 长核数（核数）
    uint32_t blockDim;        // 实际参与核数（核数；fillTotal=0 时置 1，唯一在环核空转早退）
};
