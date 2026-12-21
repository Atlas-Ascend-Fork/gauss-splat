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
// operators/calc_render_fwd_clip_last_ids_package/op_kernel/arch35/fwd_simt_vf.h
// =============================================================================
//
// calc_render_fwd_clip_last_ids SIMT VF 线程体（设计事实源 docs/calc_render_fwd_clip_last_ids/design/
// Kernel.md §9 / DESIGN-BRANCH-0.md §5.3；单分支 tilingKey=0 simt-universal）。
//
// - 全部 SIMT 编译期常量收敛于本头文件（DevView.md「编译期常量与归属」）：
//   THREAD_NUM = 1024 与 LAUNCH_BOUND / Simt::Dim3 同一 constexpr（SIMT 铁律，
//   禁止从 tiling 数据动态获取线程数）。
// - 主 VF 函数 FwdSimtCompute：1024 线程 × 1 像素/线程逐像素串行状态机，
//   承载 EWA 二次型、双 clip（clip 1 三目比较 NaN 传播 / clip 2 微贡献跳过）、
//   alpha blending 累积（T_{k-1} 前置透射率语义裁定）、per-pixel done、Kahan
//   保序累加（Overview.md 数学语义 #1–#6）。
// - 背景色 VF 函数 FwdBgCompose：每 tile 一次（批循环结束后），执行
//   color += exp(lastCumsum)·bg；不得并入 FwdSimtCompute（每批一次会重复叠加）。
// - VF 内辅助函数 TileDoneReduce：tile-done 两级 warp 归约（非 VF 入口，无
//   __simt_vf__ 标记；非末批在 FwdSimtCompute 末尾调用，全体 1024 线程参与）。
//
// include 纪律（Kernel.md §9.1，T6：禁 PipeBarrier 模板实例化错误）：仅允许
// kernel_operator.h + math_functions.h + device_warp_functions.h +
// device_sync_functions.h；禁止 device_functions.h / asc_simt.h。
// =============================================================================

#ifndef CALC_RENDER_FWD_CLIP_LAST_IDS_SIMT_VF_H
#define CALC_RENDER_FWD_CLIP_LAST_IDS_SIMT_VF_H

#include "kernel_operator.h"
#include "simt_api/math_functions.h"         // expf / logf（1-ulp 硬件 intrinsic）
#include "simt_api/device_warp_functions.h"  // 线程束投票和坐标归约
#include "simt_api/device_sync_functions.h"  // asc_threadfence_block / asc_syncthreads

// ===== SIMT 编译期常量（DevView.md「编译期常量与归属」）=====
constexpr uint32_t THREAD_NUM = 1024;               // = nPixel：threadIdx → 像素下标（1 像素/线程）
constexpr uint32_t PIXEL_PER_THREAD = 1;            // 每线程 1 像素
constexpr uint32_t WARP_SIZE = 32;                  // warp lane 数
constexpr uint32_t NUM_WARPS = THREAD_NUM / WARP_SIZE;  // 32 warp（1024/32）
constexpr uint32_t N_PIXEL_FIXED = 1024;            // tile 像素数合同（T1；host 断言同值）
constexpr uint32_t N_PIXEL_1D = 32;                 // tile 边长硬编码（基线 sqrt 改硬编码，T1）
constexpr uint32_t WARP_COLS = 8;
constexpr uint32_t WARP_ROWS = WARP_SIZE / WARP_COLS;
constexpr uint32_t WARPS_PER_ROW = N_PIXEL_1D / WARP_COLS;
constexpr uint32_t MAX_TILE_SIZE = 32;              // tile 边长上限（沿用基线）
constexpr uint32_t NUM_GS_ATTRIBUTES = 10;          // gs 属性维
constexpr uint32_t GS_ATTR_STRIDE = 16;             // 每行 16 个 float，前 10 列为输入属性
constexpr uint32_t KERNEL_GS_PER_BATCH = 256;       // 每批高斯数（每批调用一次 VF）
// 满批 256 个高斯，每个分配 4 个相邻线程，正好用满 1024 个线程。每组先并行读前 4 对属性，
// 再由组内第 0 个线程读最后一对。Ascend 950PR 上对比每个高斯用 1、2、4 个线程，
// 4 线程在 58 个基础用例上的几何平均加速比最高。
constexpr uint32_t GATHER_LANES = 4;
static_assert(KERNEL_GS_PER_BATCH * GATHER_LANES <= THREAD_NUM);
// LoadGaussianBatch 每次读 attr 和 attr + 1，只检查 attr 的上界。
// 属性数必须为偶数，否则最后一对会读到下一行，处理末行时还会越过 gs 末尾。
static_assert(NUM_GS_ATTRIBUTES % 2 == 0);
constexpr uint32_t SCALAR_PARAMS_COUNT = 5;         // VF 批参数个数（int64）
constexpr float ALPHA_CLIP = 0.999f;                // 公式 #2：α 上界裁剪（clip 1）
constexpr float ALPHA_THRESHOLD = 1.0f / 255.0f;    // 公式 #3：微贡献跳过阈值（clip 2）
constexpr float PER_PIXEL_DONE_THRESHOLD = 1.0e-4f; // 公式 #4：per-pixel done 阈值

// fwd 乘性透射率开关（编译期，默认关）：把每对样本的 logf(1-alpha) + expf(s) + Kahan
// 换成乘性 trans *= (1-alpha)（数学等价，仅 fp 舍入差异），省两个超越函数（无损，同 bwd trans-mul）
#ifndef GS_FWD_TRANS_MUL
#define GS_FWD_TRANS_MUL 0
#endif

// 高斯输入属性在 gsAttrBatch 每行中的列号
constexpr uint8_t ATTR_MEAN_X = 0, ATTR_MEAN_Y = 1;
constexpr uint8_t ATTR_CONIC_0 = 2, ATTR_CONIC_1 = 3, ATTR_CONIC_2 = 4;
constexpr uint8_t ATTR_OPACITY = 5, ATTR_COLOR_R = 6, ATTR_COLOR_G = 7;
constexpr uint8_t ATTR_COLOR_B = 8, ATTR_DEPTH = 9;
constexpr uint32_t FLOATS_PER_PAIR = sizeof(float2) / sizeof(float);
static_assert(GS_ATTR_STRIDE % FLOATS_PER_PAIR == 0);

// -----------------------------------------------------------------------------
// tile-done 两级 warp 归约（Kernel.md §9.4 / DESIGN-BRANCH-0.md §5.3）：
// 全体 1024 线程（含 P5 outbound 线程，其 doneMask=1 计入统计）各持 1 像素 done 位，
// pixIdx 为像素下标，warpId 和 laneId 分别为线程束编号和束内编号。
// 每个 warp 的 lane0 将活跃标志写到 warpReduce[warpId]。第一个 warp 并行汇总，
// 由 tid0 写入 tileSync[0]，全部像素完成时置 1。全程无原子。
// __simt_callee__ 标记：VF（__simt_vf__）函数只能调用 simt_callee 函数
// （arch35 编译器调用约定；simt_api 内部 asc_* 原语同为 __simt_callee__）。
// -----------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void TileDoneReduce(uint64_t pixIdx, uint32_t warpId, uint32_t laneId,
                                      __ubuf__ uint8_t* doneMask,
                                      __ubuf__ int32_t* warpReduce, __ubuf__ uint8_t* tileSync)
{
    static_assert(NUM_WARPS == WARP_SIZE);  // 第一个 warp 的每个线程负责一个槽。
    asc_threadfence_block();                       // ① UB 写（doneMask / 累加器写回）对块内可见
    const int32_t myDone = (int32_t)doneMask[pixIdx]; // ② 本线程 done 位（outbound 恒 1）
    const int32_t active = asc_any(myDone == 0);   // ③ 束内任一像素未完成则标记活跃
    if (laneId == 0) {                             // ④ lane0 写本 warp 槽（分槽写，无并发冲突）
        warpReduce[warpId] = active;
    }
    asc_syncthreads();                             // ⑤ 32 个 warp 槽全部写入完成
    if (warpId == 0) {                             // ⑥ 第一个 warp 并行检查所有槽
        const int32_t anyActive = asc_any(warpReduce[laneId]);
        if (laneId == 0) {
            tileSync[0] = static_cast<uint8_t>(!anyActive);
        }
    }
    asc_syncthreads();                             // ⑦ tid0 写完成对全线程可见；VF 返回后经 V_S
                                                   //    事件对 SIMD S 流水可见（§6 事件链，T3）
}

// -----------------------------------------------------------------------------
/**
 * @brief 按排序列表并行载入本批高斯。每组线程分担读取一行的 5 对属性，写到共享 UB。
 * @param[in] gs 全局高斯表，每行含 NUM_GS_ATTRIBUTES 个浮点数。
 * @param[in] ids 本批首个高斯 ID 的地址。负 ID 映射到第 0 行，超出上界时填零。
 * @param[in] nGauss 高斯表有效行数。
 * @param[in] batchSize 本批有效 ID 数量。
 * @param[in] tid 当前线程在块内的编号。
 * @param[out] attrs 按列表顺序写入的属性，每行跨度为 GS_ATTR_STRIDE，供所有像素复用。
 */
__simt_callee__ __aicore__ inline void LoadGaussianBatch(
    __gm__ const float* gs, __gm__ const int64_t* ids, int64_t nGauss, int64_t batchSize,
    uint32_t tid, __ubuf__ float* attrs)
{
    const uint32_t index = tid / GATHER_LANES;
    if (index >= batchSize) {
        return;
    }
    const int64_t id = ids[index];
    // 上游排序产生的 ID 应在 [0, nGauss) 内，nGauss 是输入 gs 的行数。
    // 沿用原标量路径对异常输入的保护。负 ID 映射到第 0 行，越过上界或表为空时填零。
    const int64_t row = id < 0 ? 0 : id;
    const uint32_t lane = tid % GATHER_LANES;
    __ubuf__ float* dst = attrs + index * GS_ATTR_STRIDE;
    // 每次只访问有效属性，避免末行越界，也兼容仅按 float 对齐的输入。
    for (uint32_t attr = lane * 2; attr < NUM_GS_ATTRIBUTES; attr += GATHER_LANES * 2) {
        if (row < nGauss) {
            const int64_t offset = row * NUM_GS_ATTRIBUTES + attr;
            dst[attr] = gs[offset];
            dst[attr + 1] = gs[offset + 1];
        } else {
            dst[attr] = 0.0f;
            dst[attr + 1] = 0.0f;
        }
    }
}

// 每行高斯属性有 6 个填充位，取其中 4 个存放屏幕空间的外接矩形。
constexpr uint32_t RECT_MIN_X = NUM_GS_ATTRIBUTES;
constexpr uint32_t RECT_MAX_X = RECT_MIN_X + 1;
constexpr uint32_t RECT_MIN_Y = RECT_MAX_X + 1;
constexpr uint32_t RECT_MAX_Y = RECT_MIN_Y + 1;
constexpr float SCREEN_LIMIT = 1048576.0f;
constexpr float MIN_DIAGONAL = 1.0e-6f;
constexpr float MIN_DET_RATIO = 0.0625f;
constexpr float MAX_BOUND_OPACITY = 1024.0f;
constexpr float ALPHA_U8_MAX = 255.0f;
// 在理论阈值和投影半径上分别留出浮点舍入余量。
constexpr float CUTOFF_LOG_FACTOR = 2.125f;
constexpr float CUTOFF_MARGIN = 0.125f;
constexpr float RADIUS_SCALE = 1.00001f;
constexpr float RADIUS_MARGIN = 0.0001f;
static_assert(RECT_MAX_Y < GS_ATTR_STRIDE);
static_assert(KERNEL_GS_PER_BATCH <= THREAD_NUM);  // 每个高斯由一个线程计算矩形。
static_assert(WARP_SIZE % WARP_COLS == 0 && N_PIXEL_1D % WARP_COLS == 0 && N_PIXEL_1D % WARP_ROWS == 0);

/**
 * @brief 为一个高斯计算屏幕空间外接矩形，供本批所有 warp 复用。
 * @param[in,out] row UB 中该高斯的属性行，共 GS_ATTR_STRIDE 个 float。
 *     从第 0～5 列读取中心、二次型系数和不透明度，将左右、上下边界依次写入第 10～13 列。
 *
 * 对正定二次型 Q = a·dx² + 2b·dx·dy + c·dy²，令 det = a·c - b²。
 * 配方可得 Q ≥ (det/c)·dx² 且 Q ≥ (det/a)·dy²，两式分别限制 X、Y 方向。
 * 有效贡献要求 Q ≤ R，其中 R = 2·ln(255·opacity)，故两轴半径为
 * sqrt(R·c/det) 和 sqrt(R·a/det)。实际计算时向外放宽边界。
 * 参数超出安全范围时，矩形覆盖整个有效坐标域，保留该高斯。
 */
__simt_callee__ __aicore__ inline void PrepareBounds(__ubuf__ float* row)
{
    const float x = row[ATTR_MEAN_X], y = row[ATTR_MEAN_Y];
    const float a = row[ATTR_CONIC_0], b = fabsf(row[ATTR_CONIC_1]), c = row[ATTR_CONIC_2];
    const float opacity = row[ATTR_OPACITY];
    // warp 只筛选坐标绝对值 ≤ 2^20 的像素。对中心取相同上限，保证 |dx|、|dy| ≤ 2^21。
    // 结合下方系数和行列式检查，逐像素二次型的各加权项绝对值至多约 2^62，避免 FP32 溢出。
    // 中心越界时保留该高斯，由原混色路径计算 alpha。
    const bool centerInRange = fabsf(x) <= SCREEN_LIMIT && fabsf(y) <= SCREEN_LIMIT;

    const bool diagonalInRange =
        a >= MIN_DIAGONAL && c >= MIN_DIAGONAL &&  // 防止 a*c 下溢；结合行列式检查，det/c 和 det/a 至少约为 6.25e-8。
        a <= SCREEN_LIMIT && c <= SCREEN_LIMIT;    // 保证 a*c <= 2^40，避免 FP32 乘积溢出。

    const bool opacityInRange =
        opacity >= ALPHA_THRESHOLD &&  // 保证投影阈值 2*ln(255*opacity) 非负；取等时中心像素仍可达标。
        opacity <= MAX_BOUND_OPACITY;  // 限制投影计算中 255*opacity 的范围；超限时保留该高斯，逐像素计算。

    const float ac = a * c;
    const float det = ac - b * b;
    // det 相对 ac 太小时，相减可能损失精度，保守地保留该高斯。
    const bool detInRange = det >= ac * MIN_DET_RATIO;
    const bool safe = centerInRange && diagonalInRange && opacityInRange && detInRange;
    // safe 为真时，Q ≥ ax·dx² 且 Q ≥ ay·dy²，分别用 ax、ay 计算 X、Y 方向的投影半径。
    // safe 为假时，1.0f 仅作占位；后续跳过半径计算，直接写入覆盖筛选域的矩形。
    const float ax = safe ? det / c : 1.0f;
    const float ay = safe ? det / a : 1.0f;
    const float scale = safe
        ? RADIUS_SCALE * sqrtf(CUTOFF_LOG_FACTOR * logf(opacity * ALPHA_U8_MAX) + CUTOFF_MARGIN)
        : 0.0f;
    const float radiusX = safe ? scale * rsqrtf(ax) + RADIUS_MARGIN : 0.0f;
    const float radiusY = safe ? scale * rsqrtf(ay) + RADIUS_MARGIN : 0.0f;
    row[RECT_MIN_X] = safe ? x - radiusX : -SCREEN_LIMIT;
    row[RECT_MAX_X] = safe ? x + radiusX : SCREEN_LIMIT;
    row[RECT_MIN_Y] = safe ? y - radiusY : -SCREEN_LIMIT;
    row[RECT_MAX_Y] = safe ? y + radiusY : SCREEN_LIMIT;
}

/**
 * @brief 判断当前 warp 是否需要对该高斯逐像素计算 alpha。
 * @param[in] row UB 中该高斯的属性行，读取 PrepareBounds 写入的四条边界。
 * @param[in] minX 当前 warp 内像素的最小横坐标。
 * @param[in] maxX 当前 warp 内像素的最大横坐标。
 * @param[in] minY 当前 warp 内像素的最小纵坐标。
 * @param[in] maxY 当前 warp 内像素的最大纵坐标。
 * @return 两个矩形相交或贴边时返回 true。任一轴上的区间完全分离时返回 false，整组跳过该高斯。
 */
__simt_callee__ __aicore__ inline bool ScreenCandidate(__ubuf__ const float* row,
    float minX, float maxX, float minY, float maxY)
{
    return minX <= row[RECT_MAX_X] && maxX >= row[RECT_MIN_X] &&
           minY <= row[RECT_MAX_Y] && maxY >= row[RECT_MIN_Y];
}

// 首批在寄存器中取初值，后续批次从 UB 读取同一像素的累计状态。
template <typename T>
__simt_callee__ __aicore__ inline T LoadPixelState(bool first, __ubuf__ const T* state, uint32_t pixIdx,
                                                   T initial)
{
    return first ? initial : state[pixIdx];
}

// -----------------------------------------------------------------------------
// FwdSimtCompute 每批调用一次，首批协同读取高斯，后续批次使用已预取的属性。
//   [0] tileCoordX / [1] tileCoordY   像素坐标（只读共享，SIMD MTE2 写入）
//   [2..5] pixOutR/G/B/D              四路输出累加器（读改写，跨批持久化 T4）
//   [6] lastCumsum / [7] kahanErr     ln 域累积透射率 s / Kahan 补偿 e（读改写）
//   [8] lastIds                       int32 逐像素最后贡献高斯 id（读改写）
//   [9] doneMask                      per-pixel done（读改写，跨批持久化）
//   [10] scalarParams                 5×int64：本批起点/tile 终点/首批标志/calPixel/batchSize
//   [11] gsAttrBatch                  每行 16 个 float，本批使用前 batchSize 行。第 0～9 列为协同读取或预取的属性，
//                                     第 10～13 列由本 VF 写入矩形边界，块内同步后各 warp 读取。
//   [12..14] gs / ids / nGauss        全局属性表、排序列表和有效高斯数。
//   [15] tileSync                     tile-done/warp 归约联合区段（写）
//                                     tileSync[0] 为 tile-done 标志，(__ubuf__ int32_t*)&tileSync[32] 为
//                                     warpReduceUb_（布局约束：warpReduceUb_ 紧邻
//                                     tileDoneUb_ 32B 槽之后，见编排类 UbBuffInit）
// 说明：背景色合成不在本 VF 内完成——VF 每批（≤256 高斯）调用一次，颜色累加器跨批
// 持久化；若在此叠加会按批数重复累加背景项。背景色合成由编排层在批循环结束后调用
// FwdBgCompose 每 tile 执行一次（见下）。
// -----------------------------------------------------------------------------
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void FwdSimtCompute(
    __ubuf__ float*    tileCoordX,
    __ubuf__ float*    tileCoordY,
    __ubuf__ float*    pixOutR,
    __ubuf__ float*    pixOutG,
    __ubuf__ float*    pixOutB,
    __ubuf__ float*    pixOutD,
    __ubuf__ float*    lastCumsum,
    __ubuf__ float*    kahanErr,
    __ubuf__ int32_t*  lastIds,
    __ubuf__ uint8_t*  doneMask,
    __ubuf__ int64_t*  scalarParams,
    __ubuf__ float*    gsAttrBatch,
    __gm__ const float* gs, __gm__ const int64_t* ids, int64_t nGauss,
    __ubuf__ uint8_t*  tileSync)
{
    // ===== 头部：索引计算 + 标量参数首读（Kernel.md §9.2）=====
    const uint64_t tid    = AscendC::Simt::GetThreadIdx();   // 0..1023
    const uint32_t warpId = tid / WARP_SIZE;
    const uint32_t laneId = tid % WARP_SIZE;
    // 每个 warp 覆盖 8 列、4 行，按像素原下标读坐标和写结果。
    const uint32_t row = warpId / WARPS_PER_ROW * WARP_ROWS + laneId / WARP_COLS;
    const uint32_t col = warpId % WARPS_PER_ROW * WARP_COLS + laneId % WARP_COLS;
    const uint32_t pixIdx = row * N_PIXEL_1D + col;
    const int64_t calPixel  = scalarParams[3];               // 实际计算像素数（== 1024）
    const int64_t batchSize = scalarParams[4];               // 本批高斯数 ≤ KERNEL_GS_PER_BATCH(256)
    const int64_t posBase   = scalarParams[0];               // 本批在排序列表中的起始位置（bwd 同系）
    __ubuf__ int32_t* warpReduce = (__ubuf__ int32_t*)&tileSync[32];  // warp 归约区（紧邻 tile-done 槽）

    // 首批直接协同读取。后续批次的属性由上一轮 MTE2 预取，并在编排层等待就绪。
    if (scalarParams[2]) {
        LoadGaussianBatch(gs, ids + posBase, nGauss, batchSize, tid, gsAttrBatch);
        asc_syncthreads();
    }

    // 每个高斯只计算一次投影矩形，供本批所有 warp 复用。
    if (static_cast<int64_t>(tid) < batchSize) {
        PrepareBounds(gsAttrBatch + tid * GS_ATTR_STRIDE);
    }
    asc_syncthreads();  // 等待所有矩形写完，并使 UB 写入对同一线程块内的其他 warp 可见。

    // ===== P5 越界像素防御（合同内恒 false；置 doneMask=1 并与全体线程共同走完归约，
    //       不参与则 tile-done 统计错，T9）=====
    const bool outbound = (pixIdx >= (uint64_t)calPixel);
    if (outbound) {
        doneMask[pixIdx] = 1;
    }

    if (!outbound) {
        // 首批直接使用初值，后续批次从 UB 接续。
        const bool first = scalarParams[2] != 0;
#if GS_FWD_TRANS_MUL
        float trans = LoadPixelState(first, lastCumsum, pixIdx, 1.0f);
        float err = 0.0f;
#else
        float s = LoadPixelState(first, lastCumsum, pixIdx, 0.0f);
        float err = LoadPixelState(first, kahanErr, pixIdx, 0.0f);
        float trans = expf(s);
#endif
        float cR = LoadPixelState(first, pixOutR, pixIdx, 0.0f);
        float cG = LoadPixelState(first, pixOutG, pixIdx, 0.0f);
        float cB = LoadPixelState(first, pixOutB, pixIdx, 0.0f);
        float cD = LoadPixelState(first, pixOutD, pixIdx, 0.0f);
        int32_t lastId = LoadPixelState(first, lastIds, pixIdx, int32_t{0});
        uint8_t done = LoadPixelState(first, doneMask, pixIdx, uint8_t{0});

        // ===== 像素坐标读入寄存器（批内只读，一次性提循环外；消除每高斯 2 次 per-thread UB
        //       读，对齐 Meta 5.3：px/py 进循环前定格，内层循环零 per-thread UB 读）=====
        const float px = tileCoordX[pixIdx];
        const float py = tileCoordY[pixIdx];

        // 每轮由整个 warp 筛选最多 32 个高斯，按原顺序逐像素混色。
        // 已完成的像素只退出本轮混色，仍须为同一 warp 的其他像素筛选下一轮高斯。
        // 任一像素坐标超出可筛选范围时，整组按原列表混色。
        const bool bounded = !asc_any(!(fabsf(px) <= SCREEN_LIMIT && fabsf(py) <= SCREEN_LIMIT));
        const float minX = asc_reduce_min(px), maxX = asc_reduce_max(px);
        const float minY = asc_reduce_min(py), maxY = asc_reduce_max(py);
        // 当前 warp 负责固定的 32 个像素，每轮检查最多 32 个高斯；所有像素均已完成时停止取下一组。
        for (uint32_t base = 0; base < batchSize && asc_any(done == 0); base += WARP_SIZE) {
            const uint32_t g = base + laneId;
            // 每个 lane 检查高斯 g。尾组中 g 超出本批的 lane 没有对应高斯，即使关闭矩形筛选也跳过。
            // candidate 为真时，各未完成像素仍需计算该高斯的 alpha。
            const bool candidate = g < batchSize && (!bounded ||
                ScreenCandidate(gsAttrBatch + g * GS_ATTR_STRIDE, minX, maxX, minY, maxY));
            // ballot 返回给各 lane 相同的掩码：第 i 位为 1 表示保留本批高斯 base+i；全零时整组像素跳过本轮高斯。
            uint32_t mask = asc_ballot(static_cast<int32_t>(candidate));
            while (mask != 0 && done == 0) {  // 当前像素完成后退出候选循环，其他未完成像素继续混色。
                const uint32_t b = base + __builtin_ctz(mask);  // 取最低置位，按原列表顺序得到本批高斯下标。
                mask &= mask - 1;  // 清除刚选中的位，本轮仍用已保存的 b 混色。
                // 本高斯全局排序位置（lastIds 记排序位置，供 bwd 判界）
                const int64_t gsPos = posBase + b;
                // 10 属性命名变量一次读（gsAttrBatch 已按排序序连续搬入）
                const auto pairs = reinterpret_cast<__ubuf__ const float2*>(gsAttrBatch + b * GS_ATTR_STRIDE);
                const float gMeanX = pairs[ATTR_MEAN_X / FLOATS_PER_PAIR].x;
                const float gMeanY = pairs[ATTR_MEAN_Y / FLOATS_PER_PAIR].y;
                const float gConic0 = pairs[ATTR_CONIC_0 / FLOATS_PER_PAIR].x;
                const float gConic1 = pairs[ATTR_CONIC_1 / FLOATS_PER_PAIR].y;
                const float gConic2 = pairs[ATTR_CONIC_2 / FLOATS_PER_PAIR].x;
                const float gOpacity = pairs[ATTR_OPACITY / FLOATS_PER_PAIR].y;
                const float gColorR = pairs[ATTR_COLOR_R / FLOATS_PER_PAIR].x;
                const float gColorG = pairs[ATTR_COLOR_G / FLOATS_PER_PAIR].y;
                const float gColorB = pairs[ATTR_COLOR_B / FLOATS_PER_PAIR].x;
                const float gDepth = pairs[ATTR_DEPTH / FLOATS_PER_PAIR].y;

                // 公式 #1：EWA二次型（四路累加器寄存器化；运算序镜像基线 Adds/Mul/Muls/Axpy 链）
                const float dx = px - gMeanX;                    // px - μx（二次型符号不变）
                const float dy = py - gMeanY;                    // py - μy
                float quad = (-gConic1) * (dx * dy);             // -c1·dx·dy
                const float xx = (-gConic0) * (dx * dx);         // -c0·dx²
                const float yy = (-gConic2) * (dy * dy);         // -c2·dy²
                quad += 0.5f * (xx + yy);
                const float w = expf(quad);                      // w = exp(−0.5·二次型)；quad→+∞ ⇒ w=0（P6）

                // 公式 #2：clip 1 上界裁剪（fminf，对齐Meta；NaN∈裁剪辑按硬件 fmin 语义）
                const float alpha = fminf(gOpacity * w, ALPHA_CLIP);

                // 公式 #3：clip 2 微贡献跳过（无 continue，用成立分支包裹）
                if (alpha >= ALPHA_THRESHOLD) {
                    // 公式 #4：T_{k-1} 捕获（贡献权重与 done 判据同用累加前透射率；颜色累加
                    //          先于 s 的 Kahan 更新）。经 calc_render-only 收敛实验确认：
                    //          fwd/bwd 必须同时用 T_{k-1}（标准自洽形式），勿改 Meta 片段的 T_k。
                    const float tPrev = trans;
                    const float nextT = tPrev * (1.0f - alpha);   // = T_k（数学等价）
                    if (nextT <= PER_PIXEL_DONE_THRESHOLD) {
                        done = 1;  // 当前像素的剩余透射率已达到早停条件，后续高斯无需再为它计算 alpha。
                        lastId = (int32_t)gsPos;
                    } else {
                        const float weight = tPrev * alpha;
                        cR += gColorR * weight;
                        cG += gColorG * weight;
                        cB += gColorB * weight;
                        cD += gDepth * weight;
                        lastId = (int32_t)gsPos;
                    }
                    // Kahan 块（done 触发位亦计入 s；保序串行，禁止并行化/重排；
                    // α ≤ 0.999 ⇒ ln(0.001) ≈ −6.9078 有界，无 −∞）
#if GS_FWD_TRANS_MUL
                    // 乘性透射率：trans *= (1-alpha)，省 logf + expf(s)（无损，同 bwd trans-mul）
                    trans *= (1.0f - alpha);
#else
                    const float y = logf(1.0f - alpha) - err;
                    const float tau = s + y;
                    err = (tau - s) - y;
                    s = tau;
                    trans = expf(s);                              // 下一高斯的累加前透射率
#endif
                }
            }
        }

        // ===== 末尾写回 UB 累加器（per-pixel 索引 pixIdx 互斥，无并发写、无原子；
        //       T4 跨批持久化，批界不重置）=====
#if GS_FWD_TRANS_MUL
        lastCumsum[pixIdx] = trans;          // 乘性透射率持久化（tile 开头置 1）
#else
        lastCumsum[pixIdx] = s;
#endif
        // Kahan 补偿跨批状态写回（T4：本区段 tile 内承载补偿项、下批首读 e 续算；
        // 编排类侧阶段 5 写回 GM 前统一清零——error 输出为数学真值 0，spec.yaml
        // formula error = np.zeros(...)、golden.py 逐像素与 0 比对）；NaN 污染链
        // （P6：NaN 沿 active 传播使 e=NaN）的补偿项对后续批无意义，置 0
        // （NaN == NaN 判 false → 0），s 已按序传播 NaN、结果不受影响
        kahanErr[pixIdx] = (err == err) ? err : 0.0f;
        pixOutR[pixIdx] = cR;
        pixOutG[pixIdx] = cG;
        pixOutB[pixIdx] = cB;
        pixOutD[pixIdx] = cD;
        lastIds[pixIdx] = lastId;
        doneMask[pixIdx] = done;
    }

    // ===== tile-done 统计（全体线程含 outbound 参与；P4 判据来源，§9.4）=====
    // 外层仅在还有下一批时读取完成标志，末批只需同步写回。
    const int64_t tileEnd = scalarParams[1];
    if (posBase + batchSize < tileEnd) {
        TileDoneReduce(pixIdx, warpId, laneId, doneMask, warpReduce, tileSync);
    } else {
        asc_threadfence_block();
        asc_syncthreads();
    }
}

// -----------------------------------------------------------------------------
// FwdBgCompose —— 背景色合成（每 tile 一次，由 SIMD 编排层在批循环结束后调用）：
//   color += T_K · bg，T_K = exp(lastCumsum)（批循环结束后的对数域累积和）。
// 必须放在“每 tile 一次”的层级：VF 每批调用、颜色累加器跨批持久化，若在 FwdSimtCompute
// 内叠加会按批数重复累加背景项（多批 >256 高斯时颜色系统性偏离）。
// useBgColor == 0 时由调用方跳过本 VF，保证关闭特性时输出与改动前逐位一致。
// -----------------------------------------------------------------------------
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void FwdBgCompose(
    __ubuf__ float*   pixOutR,
    __ubuf__ float*   pixOutG,
    __ubuf__ float*   pixOutB,
    __ubuf__ float*   lastCumsum,
    __ubuf__ float*   bgColor,
    int64_t           calPixel)
{
    const uint64_t tid = AscendC::Simt::GetThreadIdx();
    if (tid < static_cast<uint64_t>(calPixel)) {
        const float tFinal = expf(lastCumsum[tid]);   // T_K = e^{s_K}
        pixOutR[tid] += tFinal * bgColor[0];
        pixOutG[tid] += tFinal * bgColor[1];
        pixOutB[tid] += tFinal * bgColor[2];
    }
    // 与同文件其他 VF 一致：写回 pixOut 后 fence + 全线程同步，保证后续 MTE3 读回顺序。
    asc_threadfence_block();
    asc_syncthreads();
}

// -----------------------------------------------------------------------------
// FwdAlphaOut —— 逐像素 alpha 计算（每 tile 一次，由 SIMD 编排层在批循环结束后调用）：
//   alpha = 1 - T_K，对数域 T_K = exp(lastCumsum)；乘性模式下 T_K = lastCumsum。
// 必须放在“每 tile 一次”的层级：批循环中 lastCumsum 为非终态（会被回退改写）。
// 空 tile 由编排层在阶段 2 直接清零（T_K = 1 ⇒ alpha = 0），不进入本 VF。
// -----------------------------------------------------------------------------
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void FwdAlphaOut(__ubuf__ float *lastCumsum,
                                                                        __ubuf__ float *alpha, int64_t calPixel)
{
    const uint64_t tid = AscendC::Simt::GetThreadIdx();
    if (tid < static_cast<uint64_t>(calPixel)) {
#if GS_FWD_TRANS_MUL
        alpha[tid] = 1.0f - lastCumsum[tid]; // 乘性透射率：T_K 直接存于 lastCumsum
#else
        alpha[tid] = 1.0f - expf(lastCumsum[tid]); // T_K = e^{s_K}
#endif
    }
    asc_threadfence_block();
    asc_syncthreads();
}

#endif // CALC_RENDER_FWD_CLIP_LAST_IDS_SIMT_VF_H