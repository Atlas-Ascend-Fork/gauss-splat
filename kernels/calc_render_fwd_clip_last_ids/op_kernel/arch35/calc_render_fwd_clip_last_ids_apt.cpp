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
// operators/calc_render_fwd_clip_last_ids_package/op_kernel/arch35/calc_render_fwd_clip_last_ids_apt.cpp
// =============================================================================
//
// calc_render_fwd_clip_last_ids kernel 入口 + SIMD 侧编排类（Ascend950 / arch35 / SIMT，
// 设计事实源 docs/calc_render_fwd_clip_last_ids/design/Kernel.md §1–§8 +
// DESIGN-BRANCH-0.md §3–§5；单分支 tilingKey=0 simt-universal，kernel 模板
// 无参、binary 实例数 = 1）。
//
// 每个核依次处理分配到的 tile。每批调用一次 VF，首批由线程协同载入高斯，后续批次由 MTE2 预取。
// 批循环结束后合成可选背景、计算 alpha 并写回六路输出。
// workspace = 0（无跨核交换，核间 tile 分区互斥）。
// =============================================================================

#include "calc_render_fwd_clip_last_ids.h"

using namespace AscendC;

// 保留像素状态和首批属性的原有布局，在 alpha 后追加第二个属性槽和两批 ID。
constexpr uint32_t SECOND_ATTR_OFFSET = 62688;
constexpr uint32_t FIRST_IDS_OFFSET = SECOND_ATTR_OFFSET + KERNEL_GS_PER_BATCH * GS_ATTR_STRIDE * sizeof(float);
constexpr uint32_t IDS_BATCH_BYTES = KERNEL_GS_PER_BATCH * sizeof(int64_t);
constexpr uint32_t SECOND_IDS_OFFSET = FIRST_IDS_OFFSET + IDS_BATCH_BYTES;
constexpr uint32_t UB_LAYOUT_BYTES = SECOND_IDS_OFFSET + IDS_BATCH_BYTES;
static_assert(UB_LAYOUT_BYTES <= 120 * 1024);
static_assert(GS_ATTR_STRIDE <= 2 * NUM_GS_ATTRIBUTES);  // 非末行搬运最多跨入下一行。

// =============================================================================
// CalcRenderFwdClipLastidsKernel — SIMD 侧编排类（高斯属性与 ID 双缓冲；像素级
// 数学全部下沉 VF 线程体 fwd_simt_vf.h，编排类只做「阶段化流水线 + 批循环 +
// VF 启动 + 批尾判定 + 六路写回」；Kernel.md §2 类声明逐成员对齐）
// =============================================================================
class CalcRenderFwdClipLastidsKernel {
public:
    __aicore__ inline CalcRenderFwdClipLastidsKernel() {}

    __aicore__ inline void Init(GM_ADDR gs, GM_ADDR tileCoords, GM_ADDR offsets, GM_ADDR gsIds, GM_ADDR bgColor,
                                GM_ADDR color, GM_ADDR depth, GM_ADDR lastCumsum, GM_ADDR error, GM_ADDR lastIds,
                                GM_ADDR alpha, const CalcRenderFwdClipLastidsTilingData *tilingData, TPipe *pipe);
    __aicore__ inline void loopProcess();                // 跨核步进分区调度（§3，Task 30 golden 覆盖语义）
    __aicore__ inline void Finish();                     // 末事件令牌消化（事件配对平衡）

private:
    __aicore__ inline void PrefetchNextBatch(int64_t next, int64_t tileEnd, bool& useAlt);
    __aicore__ inline void PrefetchBatch(int64_t start, int64_t batchSize,
                                         LocalTensor<float>& attrUb, LocalTensor<int64_t>& idsUb);

    __aicore__ inline void UbBuffInit(TPipe* pipe);      // 单 buffer UB 布局（T4）
    __aicore__ inline void Process(int64_t tileIdx);     // 逐 tile 阶段化流水线（§5）
    __aicore__ inline void CopyOutTile(GlobalTensor<float> &colorRGm, GlobalTensor<float> &colorGGm,
                                       GlobalTensor<float> &colorBGm, GlobalTensor<float> &depthGm,
                                       GlobalTensor<float> &lastCumsumGm, GlobalTensor<float> &errorGm,
                                       GlobalTensor<int32_t> &lastIdsGm,
                                       GlobalTensor<float> &alphaGm); // 六路写回（§8）

    // ===== 标量状态 =====
    int64_t vecIdx_;            // 核逻辑号 = GetBlockIdx()*GetSubBlockNum() + GetSubBlockIdx()
    int64_t vecNum_;            // AIV 核数（以 TilingData.blockDim 为准，T7）
    int64_t nPixel_;            // 断言/兜底校验用（== N_PIXEL_FIXED 1024，T9）
    int64_t tileNum_;           // offsets 三段布局段界推导
    int64_t nGauss_;            // 高斯表有效行数，供 VF 检查 ID
    int64_t nIds_;              // gsIds 长度 = TilingData.totalGauss（Task 30：段界防御
                                // 裁剪上界，对齐 golden.py:74-76 clip(segStart/segEnd,0,nIds)）
    int64_t calPixel_;          // 实际计算像素数 = min(nPixel_, MAX_TILE_SIZE*MAX_TILE_SIZE) = 1024
    int64_t nPixel1d_;          // tile 边长硬编码 32（基线运行时 sqrt 改硬编码，T1）
    // ===== 事件 ID（单 buffer，6 类各 1 对，T6；Init 一次性 Alloc、全程复用；
    //       AllocEventID 返回 TEventID(int8_t)，SetFlag/WaitFlag 形参 int32_t 直接兼容）=====
    TEventID mte3Mte2Id_;      // 单 buffer 跨 tile 串行点（上一 tile 写回 → 本 tile 载入）
    TEventID mte2VId_;         // MTE2 → V（数据搬运 → VF 计算）
    TEventID vMte3Id_;         // V → MTE3（VF 计算/清零 → 写回）
    TEventID mte2SId_;         // MTE2 → S（背景色或预取 ID 载入 → Scalar 读）
    TEventID vSId_;            // V → S（VF 写 tileDone → Scalar 读）
    TEventID sVId_;            // S → V（Scalar 写参数/复位 → VF 读）
    // ===== GM 绑定（4 个必选输入、可选背景色和 6 个输出；color 按 R/G/B 三平面基地址拆分）=====
    GlobalTensor<float> gsGm_;            // [NGauss, 10]
    GlobalTensor<float> tileCoordsGm_;    // [TileNum, 2, 1024]
    GlobalTensor<int64_t> coreOffsetsGm_; // offsets 第 1 段：[0, vecNum) 各核累积调度 tile 数量
                                          //   （loopProcess 读[vecIdx-1]/[vecIdx] 定本核调度段）
    GlobalTensor<int64_t> scheduleGm_;    // offsets 第 2 段：[vecNum, vecNum+TileNum) 负载均衡 tile 调度序
    GlobalTensor<int64_t> tileOffsetsGm_; // offsets 第 3 段：[vecNum+TileNum, vecNum+2*TileNum) 累计高斯偏移 end[k]
    GlobalTensor<int64_t> gsIdsGm_;       // [TotalGauss] 深度排序高斯全局 id
    GlobalTensor<float> bgColorGm_;       // [3] 背景色（可选输入索引 4；未置位时不绑定）
    GlobalTensor<float> colorRGm_;        // color[0] 平面基址（R），[TileNum, 1024]
    GlobalTensor<float> colorGGm_;        // color[1] 平面基址（G）
    GlobalTensor<float> colorBGm_;        // color[2] 平面基址（B）
    GlobalTensor<float> depthGm_;         // [TileNum, 1024]
    GlobalTensor<float> lastCumsumGm_;    // [TileNum, 1024]
    GlobalTensor<float> errorGm_;         // [TileNum, 1024]
    GlobalTensor<int32_t> lastIdsGm_;     // [TileNum, 1024]（替代基线 gsClipIndex/alphaClipIndex，T2）
    GlobalTensor<float> alphaGm_;         // [TileNum, 1024] 逐像素 alpha = 1 - T_K（一等输出）
    // ===== UB 区段基址（单 buffer，TBuf VECCALC 统一划分，布局表见 UbBuffInit 注释）=====
    LocalTensor<float> tileCoordX_;       // 1024 像素 X 坐标
    LocalTensor<float> tileCoordY_;       // 1024 像素 Y 坐标
    LocalTensor<float> pixOutR_;          // R 通道输出累加器
    LocalTensor<float> pixOutG_;          // G 通道输出累加器
    LocalTensor<float> pixOutB_;          // B 通道输出累加器
    LocalTensor<float> pixOutD_;          // depth 输出累加器
    LocalTensor<float> lastCumsum_;       // ln 域累积透射率 s = Σ ln(1−α)
    LocalTensor<float> error_;            // Kahan 补偿误差累加器
    LocalTensor<int32_t> lastIds_;        // 逐像素最后贡献高斯全局索引
    LocalTensor<float> alpha_;            // 逐像素 alpha = 1 - T_K（批循环后按 tile 计算一次）
    LocalTensor<uint8_t> doneMaskUb_;     // per-pixel done（跨 VF 调用持久化）
    LocalTensor<int64_t> scalarParamsUb_; // 5×int64：本批起点/tile 终点/首批标志/calPixel/batchSize
    LocalTensor<float> bgColorUb_;        // [3] 背景色（复用原 Exp 保留位，4KB 槽，32B 对齐）
    LocalTensor<float> gsAttrBatchUb_;    // 首批协同载入，之后与第二个属性槽交替使用
    LocalTensor<float> gsAttrBatchAltUb_;
    LocalTensor<int64_t> gsIdsBatchUb_;
    LocalTensor<int64_t> gsIdsBatchAltUb_;
    LocalTensor<uint8_t> tileDoneUb_;     // tile-done 标志：SIMT VF 写、SIMD Scalar 读
    LocalTensor<int32_t> warpReduceUb_;   // 32 warp × int32 归约暂存
    // ===== 背景色特性状态 =====
    int32_t useBgColor_ = 0;              // 1 = 背景色特性开启（bgColor 合法性已由 csrc/Host 保证）
    float bgR_ = 0.0f;                    // 背景色标量副本：空 tile 快速路径写回用
    float bgG_ = 0.0f;
    float bgB_ = 0.0f;
};

// -----------------------------------------------------------------------------
// Init — GM 绑定 / 核号 / 事件 / TilingData 消费（Kernel.md §4）
// -----------------------------------------------------------------------------
__aicore__ inline void
CalcRenderFwdClipLastidsKernel::Init(GM_ADDR gs, GM_ADDR tileCoords, GM_ADDR offsets, GM_ADDR gsIds, GM_ADDR bgColor,
                                     GM_ADDR color, GM_ADDR depth, GM_ADDR lastCumsum, GM_ADDR error, GM_ADDR lastIds,
                                     GM_ADDR alpha, const CalcRenderFwdClipLastidsTilingData *tilingData, TPipe *pipe)
{
    // ===== 核号（vecNum 以 TilingData.blockDim 为准，与 host SetBlockDim / offsets
    //       第一段长度同源同值，T7；AIV-only 下 GetBlockNum 与 blockDim 一致）=====
    vecIdx_ = GetBlockIdx() * GetSubBlockNum() + GetSubBlockIdx();
    vecNum_ = (int64_t)tilingData->blockDim;

    // ===== TilingData 消费（断言/兜底 + 运行时维，T9；nPixel_1d 硬编码 32，T1）=====
    nPixel_  = tilingData->nPixel;
    nPixel1d_ = (int64_t)N_PIXEL_1D;
    calPixel_ = (nPixel_ > (int64_t)(MAX_TILE_SIZE * MAX_TILE_SIZE))
                ? (int64_t)(MAX_TILE_SIZE * MAX_TILE_SIZE) : nPixel_;   // = 1024
    tileNum_ = tilingData->tileNum;
    nGauss_  = tilingData->nGauss;
    nIds_    = tilingData->totalGauss;   // gsIds 长度（Task 30 段界防御）

    // ===== 背景色特性：可选输入 bgColor 是否存在由 Host/csrc 语义保证。=====
    useBgColor_ = (bgColor != nullptr) ? 1 : 0;

    // ===== 事件 ID（单 buffer 6 类各 1 对，T6；Init 一次性 Alloc、kernel 生命周期复用，
    //       不逐 tile 重复分配释放——AllocEventID/ReleaseEventID 成对纪律）=====
    mte3Mte2Id_ = pipe->AllocEventID<HardEvent::MTE3_MTE2>();
    mte2VId_    = pipe->AllocEventID<HardEvent::MTE2_V>();
    vMte3Id_    = pipe->AllocEventID<HardEvent::V_MTE3>();
    mte2SId_    = pipe->AllocEventID<HardEvent::MTE2_S>();
    vSId_       = pipe->AllocEventID<HardEvent::V_S>();
    sVId_       = pipe->AllocEventID<HardEvent::S_V>();

    // ===== GM 绑定：4 输入 =====
    gsGm_.SetGlobalBuffer((__gm__ float *)gs);                     // [NGauss, 10]
    tileCoordsGm_.SetGlobalBuffer((__gm__ float *)tileCoords);     // [TileNum, 2, 1024]
    gsIdsGm_.SetGlobalBuffer((__gm__ int64_t *)gsIds);             // [TotalGauss]
    if (useBgColor_ != 0) {
        // bgColor 合法性由 csrc / Host Tiling 保证；此处不再静默关闭特性。
        bgColorGm_.SetGlobalBuffer((__gm__ float *)bgColor);   // [3] 背景色（可选输入）
    }
    // offsets 三段布局（基线同款：SetGlobalBuffer 基址 + 段内偏移视图）
    coreOffsetsGm_.SetGlobalBuffer((__gm__ int64_t *)offsets);     // 第 1 段 [0, vecNum)
    scheduleGm_   = coreOffsetsGm_[vecNum_];                       // 第 2 段（tile 调度序）
    tileOffsetsGm_= scheduleGm_[tileNum_];                         // 第 3 段（累计高斯偏移 end[k]）

    // ===== GM 绑定：6 输出（color 按三平面基地址拆分，与基线一致）=====
    colorRGm_.SetGlobalBuffer((__gm__ float *)color, tileNum_ * nPixel_);  // R 平面 [0, TileNum*1024)
    colorGGm_ = colorRGm_[tileNum_ * nPixel_];                             // G 平面
    colorBGm_ = colorGGm_[tileNum_ * nPixel_];                             // B 平面
    depthGm_.SetGlobalBuffer((__gm__ float *)depth, tileNum_ * nPixel_);
    lastCumsumGm_.SetGlobalBuffer((__gm__ float *)lastCumsum);
    errorGm_.SetGlobalBuffer((__gm__ float *)error);
    lastIdsGm_.SetGlobalBuffer((__gm__ int32_t *)lastIds);                 // 替代基线双 clip 数组（T2）
    alphaGm_.SetGlobalBuffer((__gm__ float *)alpha);                       // [TileNum, 1024] alpha 一等输出

    // ===== 跨 tile 串行点预置令牌（单 buffer MTE3_MTE2 配对纪律：Init 预置 1 枚，
    //       每 tile 阶段 1 Wait 消费 + CopyOut 末 Set 补充，Finish 消化末枚/空载枚）=====
    SetFlag<HardEvent::MTE3_MTE2>(mte3Mte2Id_);

    // ===== 核内共享 UB（单 buffer，T4）=====
    UbBuffInit(pipe);

    // ===== 背景色一次性载入（可选输入，全 tile 复用）：3×float = 12B，
    //       DataCopyPad 精确长度，不越读 bgColor 张量末尾；随后同步到 S（标量副本，
    //       空 tile 快速路径写回用）与 V（VF 读 UB）两条流水 =====
    if (useBgColor_ != 0) {
        DataCopyExtParams bgCopyParams{1, static_cast<uint32_t>(3U * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> bgPadParams{false, 0, 0, 0};
        DataCopyPad(bgColorUb_, bgColorGm_[0], bgCopyParams, bgPadParams);
        SetFlag<HardEvent::MTE2_S>(mte2SId_);
        WaitFlag<HardEvent::MTE2_S>(mte2SId_);
        bgR_ = bgColorUb_.GetValue(0);
        bgG_ = bgColorUb_.GetValue(1);
        bgB_ = bgColorUb_.GetValue(2);
        SetFlag<HardEvent::MTE2_V>(mte2VId_);
        WaitFlag<HardEvent::MTE2_V>(mte2VId_);
    }
}

// -----------------------------------------------------------------------------
// UbBuffInit — 单 buffer UB 布局（Kernel.md §4 / DESIGN-BRANCH-0.md §4 逐段字节账）：
// TBuf VECCALC 一次性 120KB（= ubSize 248KB − DCache 预留 128KB；容量校验在入口
// 按 TilingData.ubSize 完成），各区段合计 83168B，各段基址 32B 对齐
// （scalarParamsUb_ 取 64B 槽：40B 有效 + 24B padding，保证 gsAttrBatchUb_ 32B
// 基址——API.md §3 回改 F1；warpReduceUb_ 紧邻 tileDoneUb_ 32B 槽之后，与 VF 内
// tileSync[32] 联合区段一致）。
// -----------------------------------------------------------------------------
__aicore__ inline void CalcRenderFwdClipLastidsKernel::UbBuffInit(TPipe* pipe)
{
    TBuf<QuePosition::VECCALC> ubBuf;
    pipe->InitBuffer(ubBuf, 120 * 1024);             // 248KB − DCache 128KB（HostTiling.md §4）
    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    tileCoordX_    = ub[0].ReinterpretCast<float>();      // 基址 0B，4KB：1024 float 像素 X 坐标
    tileCoordY_    = ub[4096].ReinterpretCast<float>();   // 4096B，4KB：1024 float 像素 Y 坐标
    pixOutR_       = ub[8192].ReinterpretCast<float>();   // 8192B，4KB：R 输出累加器
    pixOutG_       = ub[12288].ReinterpretCast<float>();  // 12288B，4KB：G 输出累加器
    pixOutB_       = ub[16384].ReinterpretCast<float>();  // 16384B，4KB：B 输出累加器
    pixOutD_       = ub[20480].ReinterpretCast<float>();  // 20480B，4KB：depth 输出累加器
    lastCumsum_    = ub[24576].ReinterpretCast<float>();  // 24576B，4KB：ln 域累积透射率 s
    error_         = ub[28672].ReinterpretCast<float>();  // 28672B，4KB：Kahan 补偿跨批状态（tile 内）/
                                                          //   写回前清零的 error 输出区（阶段 5）
    lastIds_       = ub[32768].ReinterpretCast<int32_t>();// 32768B，4KB：int32×1024
    bgColorUb_     = ub[36864].ReinterpretCast<float>();  // 36864B，4KB：背景色 RGB（复用原 Exp 保留位）
    doneMaskUb_    = ub[40960].ReinterpretCast<uint8_t>();// 40960B，1KB：uint8×1024 per-pixel done
    scalarParamsUb_ = ub[41984].ReinterpretCast<int64_t>();// 41984B，64B 槽：5×int64(40B) + 24B padding
    gsAttrBatchUb_ = ub[42048].ReinterpretCast<float>();  // 42048B，16KB：256 高斯 × 16 float
    // 后三段按字节紧接属性区末尾（42048 + 256 × 16 × 4 = 58432），保持 warpReduce 位于 tileSync + 32。
    tileDoneUb_    = ub[58432].ReinterpretCast<uint8_t>();// 58432B，32B 槽（1 有效）：tile-done 标志
    warpReduceUb_  = ub[58464].ReinterpretCast<int32_t>();// 58464B，128B：32 warp × int32 归约暂存
    alpha_ = ub[58592].ReinterpretCast<float>();          // 58592B，4KB：逐像素 alpha = 1 - T_K
    gsAttrBatchAltUb_ = ub[SECOND_ATTR_OFFSET].ReinterpretCast<float>();
    gsIdsBatchUb_ = ub[FIRST_IDS_OFFSET].ReinterpretCast<int64_t>();
    gsIdsBatchAltUb_ = ub[SECOND_IDS_OFFSET].ReinterpretCast<int64_t>();
    // 合计 83168 B，仍在 120 KiB 的 TBuf 中。
}

// -----------------------------------------------------------------------------
// loopProcess — 核间调度（Kernel.md）
// 各核按offsets调度表（gsplat get_render_schedule 排序后的负载均衡 schedule）
// 处理自己的连续调度段，尊重host侧以高斯球预做的工作均衡：
//   startIdx = (vecIdx>0) ? coreOffsetsGm_[vecIdx-1] : 0
//   endIdx   = coreOffsetsGm_[vecIdx]
//   for s in [startIdx, endIdx): tileIdx = scheduleGm_[s]; Process(tileIdx)
// 相比原[跨核步进分区（tileIdx = vecIdx + k·vecNum）]丢掉的负载均衡，本版
// 恢复强制要求的调度模型：每个核拿到一段按高斯数均衡的连续调度 tile，
// 避免重 tile 在个别核上扎堆导致整 op 卡在最慢核（load imbalance 放大耗时）。
// 空载核（coreOffset 区间为空 / P0）循环体不执行，Finish 消化 Init 预置令牌。
// 无跨核同步（核间 tile 分区互斥，不用 SyncAll / workspace）。
// -----------------------------------------------------------------------------
__aicore__ inline void CalcRenderFwdClipLastidsKernel::loopProcess()
{
    int64_t startScheduleIdx = 0;
    if (vecIdx_ > 0) {
        startScheduleIdx = coreOffsetsGm_.GetValue(vecIdx_ - 1);    // offsets[vecIdx-1]
    }
    int64_t endScheduleIdx = coreOffsetsGm_.GetValue(vecIdx_);      // offsets[vecIdx]
    for (int64_t s = startScheduleIdx; s < endScheduleIdx; ++s) {
        int64_t tileIdx = scheduleGm_.GetValue(s);                  // schedule[s] → tile
        Process(tileIdx);
    }
    Finish();
}

// -----------------------------------------------------------------------------
// Finish — 末事件令牌消化（MTE3_MTE2 配对平衡：消化末 tile CopyOut 补充的令牌，
// 或空载核 Init 预置的令牌；REF_SAMPLE 同款收尾纪律）。
// -----------------------------------------------------------------------------
__aicore__ inline void CalcRenderFwdClipLastidsKernel::Finish()
{
    WaitFlag<HardEvent::MTE3_MTE2>(mte3Mte2Id_);
}

// -----------------------------------------------------------------------------
// Process — 逐 tile 阶段化流水线（Kernel.md §5；SIMD 侧编排，像素数学在 VF）：
//   阶段 0 段界与 tile 平面视图 → 阶段 1 载像素坐标（MTE2）→ 阶段 2 等待坐标就绪
//   → 阶段 3 空 tile 快速路径（P1）→ 阶段 4 批循环（P2/P3，256 高斯/批；4a 批参数
//   下发 / 4b～4c VF 混色与下一批预取 / 4d tile-done 判定 P4）→ 阶段 5 六路写回。
// -----------------------------------------------------------------------------
__aicore__ inline void CalcRenderFwdClipLastidsKernel::Process(int64_t tileIdx)
{
    // ===== 阶段 0：段界与 tile 平面视图（Task 30：段界防御裁剪至 [0, nIds_]，
    //       对齐 golden.py:74-76 segStart/segEnd = clip(end[k-1]/end[k], 0, nIds)、
    //       segLen = max(segEnd−segStart, 0)——合同外 offsets（end 越过 gsIds 末尾 /
    //       负值 / 非单调）不再越界读 gsIds：裁剪后批循环区间 [prevOffset,
    //       currOffset) ⊆ [0, nIds_] 恒界内；segLen ≤ 0 走 P1 空 tile 快速路径）=====
    int64_t prevOffset = (tileIdx > 0) ? tileOffsetsGm_.GetValue(tileIdx - 1) : 0;  // end[k-1]（end[-1]=0）
    int64_t currOffset = tileOffsetsGm_.GetValue(tileIdx);                          // end[k]
    if (prevOffset < 0) { prevOffset = 0; }
    if (prevOffset > nIds_) { prevOffset = nIds_; }
    if (currOffset < 0) { currOffset = 0; }
    if (currOffset > nIds_) { currOffset = nIds_; }
    GlobalTensor<float> tileCoordsGm  = tileCoordsGm_[tileIdx * 2 * nPixel_];
    GlobalTensor<float> tileColorRGm = colorRGm_[tileIdx * nPixel_];   // tile 行平面视图（三平面 + 四路）
    GlobalTensor<float> tileColorGGm = colorGGm_[tileIdx * nPixel_];
    GlobalTensor<float> tileColorBGm = colorBGm_[tileIdx * nPixel_];
    GlobalTensor<float> tileDepthGm  = depthGm_[tileIdx * nPixel_];
    GlobalTensor<float> tileLastCumsumGm = lastCumsumGm_[tileIdx * nPixel_];
    GlobalTensor<float> tileErrorGm  = errorGm_[tileIdx * nPixel_];
    GlobalTensor<int32_t> tileLastIdsGm = lastIdsGm_[tileIdx * nPixel_];
    GlobalTensor<float> tileAlphaGm = alphaGm_[tileIdx * nPixel_];

    // ===== 阶段 1：载像素坐标（MTE2；上一 tile 写回完成后再启动，单 buffer 跨 tile
    //       串行点 §6——Wait 消费 Init 预置令牌（首 tile）或上一 tile CopyOut 末 Set）=====
    WaitFlag<HardEvent::MTE3_MTE2>(mte3Mte2Id_);
    // 空 tile 只写初值或背景色，无需读取像素坐标。两条路径都要等上一 tile 写回完成。
    if (currOffset > prevOffset) {
        DataCopy(tileCoordX_, tileCoordsGm[0], calPixel_);           // X 平面 [:, 0, :]（4KB 定长，32B 倍数）
        DataCopy(tileCoordY_, tileCoordsGm[nPixel_], calPixel_);     // Y 平面 [:, 1, :]
    }

    // ===== 阶段 2：等待坐标就绪。非空 tile 由首批线程直接初始化状态。=====
    SetFlag<HardEvent::MTE2_V>(mte2VId_);
    WaitFlag<HardEvent::MTE2_V>(mte2VId_);
    // ===== 阶段 3：空 tile 快速路径（P1）——初始化输出，按需填入背景色后写回
    //       （Task 30：判据从 prevOffset == currOffset 放宽为 segLen ≤ 0，即
    //       currOffset ≤ prevOffset——对齐 golden segLen = max(segEnd−segStart, 0)，
    //       合同外非单调 end 的倒挂段亦为空 tile）=====
    if (currOffset <= prevOffset) {
        Duplicate(pixOutR_, (float)0.0, (int32_t)calPixel_);
        Duplicate(pixOutG_, (float)0.0, (int32_t)calPixel_);
        Duplicate(pixOutB_, (float)0.0, (int32_t)calPixel_);
        Duplicate(pixOutD_, (float)0.0, (int32_t)calPixel_);
#if GS_FWD_TRANS_MUL
        Duplicate(lastCumsum_, (float)1.0, (int32_t)calPixel_);   // 乘性透射率：trans 初始 = 1
#else
        Duplicate(lastCumsum_, (float)0.0, (int32_t)calPixel_);
#endif
        Duplicate(error_, (float)0.0, (int32_t)calPixel_);
        Duplicate(lastIds_, (int32_t)0, (int32_t)calPixel_);         // 无贡献像素为 0（Interface.md）
        Duplicate(alpha_, (float)0.0, (int32_t)calPixel_);           // 空 tile alpha == 0（T_K = 1）
        Duplicate(doneMaskUb_, (uint8_t)0, (int32_t)calPixel_);      // per-pixel done 复位（批界不复位）

        // bg_color：空 tile 无高斯贡献（T_K = 1），输出颜色即背景色本身。
        // 背景分量为 -0.0 时归一为 +0.0，保证与关闭背景时的零值逐位一致。
        if (useBgColor_ != 0) {
            // -0.0 + 0.0 = +0.0（IEEE，非 fast-math 下不被折叠），无分支归一
            Duplicate(pixOutR_, bgR_ + 0.0f, (int32_t)calPixel_);
            Duplicate(pixOutG_, bgG_ + 0.0f, (int32_t)calPixel_);
            Duplicate(pixOutB_, bgB_ + 0.0f, (int32_t)calPixel_);
        }
        SetFlag<HardEvent::V_MTE3>(vMte3Id_);
        WaitFlag<HardEvent::V_MTE3>(vMte3Id_);
        CopyOutTile(tileColorRGm, tileColorGGm, tileColorBGm, tileDepthGm, tileLastCumsumGm, tileErrorGm, tileLastIdsGm,
                    tileAlphaGm);
        return;
    }

    // ===== 阶段 4：批循环（P2 单批 / P3 多批；256 高斯/批，KERNEL_GS_PER_BATCH）=====
    tileDoneUb_.SetValue(0, (uint8_t)0);             // tile-done 复位（S 写 → V 读，4c 前 S_V 保证）
    bool useAlt = false;
    int64_t i = prevOffset;
    while (i < currOffset) {
        int64_t batchSize = (currOffset - i < (int64_t)KERNEL_GS_PER_BATCH)
                            ? (currOffset - i) : (int64_t)KERNEL_GS_PER_BATCH;  // 批尾可 < 256
        // 4a. 标量参数下发（5×int64，VF 内首读，§9.2；S 写 → VF 读，4c 前 S_V 保证）
        //     [0] 必须是“本批”在排序列表中的起始位置 i（运行游标），而非 tile 起始
        //     prevOffset：VF 侧 lastIds 记 posBase+b（全局排序位置），bwd 用
        //     batchStart+t（同为排序位置）判界，二者必须同系。
        scalarParamsUb_.SetValue(0, i);
        scalarParamsUb_.SetValue(1, currOffset);
        scalarParamsUb_.SetValue(2, i == prevOffset);
        scalarParamsUb_.SetValue(3, calPixel_);
        scalarParamsUb_.SetValue(4, batchSize);
        // 4b～4c. 参数写入完成后启动 VF，首批由线程读取高斯 ID 和属性。
        SetFlag<HardEvent::S_V>(sVId_);
        WaitFlag<HardEvent::S_V>(sVId_);
        __ubuf__ float*    tileCoordXPtr   = (__ubuf__ float*)tileCoordX_.GetPhyAddr();
        __ubuf__ float*    tileCoordYPtr   = (__ubuf__ float*)tileCoordY_.GetPhyAddr();
        __ubuf__ float*    pixOutRPtr      = (__ubuf__ float*)pixOutR_.GetPhyAddr();
        __ubuf__ float*    pixOutGPtr      = (__ubuf__ float*)pixOutG_.GetPhyAddr();
        __ubuf__ float*    pixOutBPtr      = (__ubuf__ float*)pixOutB_.GetPhyAddr();
        __ubuf__ float*    pixOutDPtr      = (__ubuf__ float*)pixOutD_.GetPhyAddr();
        __ubuf__ float*    lastCumsumPtr   = (__ubuf__ float*)lastCumsum_.GetPhyAddr();
        __ubuf__ float*    errorPtr        = (__ubuf__ float*)error_.GetPhyAddr();
        __ubuf__ int32_t*  lastIdsPtr      = (__ubuf__ int32_t*)lastIds_.GetPhyAddr();
        __ubuf__ uint8_t*  doneMaskPtr     = (__ubuf__ uint8_t*)doneMaskUb_.GetPhyAddr();
        __ubuf__ int64_t*  scalarParamsPtr = (__ubuf__ int64_t*)scalarParamsUb_.GetPhyAddr();
        __ubuf__ float*    gsAttrBatchPtr  =
            (__ubuf__ float*)(useAlt ? gsAttrBatchAltUb_.GetPhyAddr() : gsAttrBatchUb_.GetPhyAddr());
        __ubuf__ uint8_t*  tileSyncPtr     = (__ubuf__ uint8_t*)tileDoneUb_.GetPhyAddr();
        asc_vf_call<FwdSimtCompute>(AscendC::Simt::Dim3(THREAD_NUM),
            tileCoordXPtr, tileCoordYPtr, pixOutRPtr, pixOutGPtr, pixOutBPtr, pixOutDPtr,
            lastCumsumPtr, errorPtr, lastIdsPtr, doneMaskPtr, scalarParamsPtr,
            gsAttrBatchPtr, gsGm_.GetPhyAddr(), gsIdsGm_.GetPhyAddr(), nGauss_, tileSyncPtr);
        PrefetchNextBatch(i + batchSize, currOffset, useAlt);
        // V → S：Scalar 等 VF 完成（下一批 4a 覆写 scalarParams / 4d 读 tileDone 的前置）
        SetFlag<HardEvent::V_S>(vSId_);
        WaitFlag<HardEvent::V_S>(vSId_);
        i += batchSize;
        // 4d. 批尾 tile-done 判定（P4，T3）：全 1024 像素 done ⇒ tile 早停（数学结果不变）
        if (i < currOffset && tileDoneUb_.GetValue(0) == 1) {
            break;
        }
    }

    // ===== 阶段 4.5：背景色合成（每 tile 一次，批循环结束后；bg_color 特性）=====
    // 不能在 FwdSimtCompute（每批一次）内叠加，否则多批（>256 高斯/tile）会按批数
    // 重复累加背景项。此处 lastCumsum_ 已是本 tile 全部批处理完的 s_K，
    // 逐像素计算 T_K = exp(s_K) 后执行 color += T_K · bg；特性关闭时整段跳过。
    if (useBgColor_ != 0) {
        __ubuf__ float* pixOutRPtr   = (__ubuf__ float*)pixOutR_.GetPhyAddr();
        __ubuf__ float* pixOutGPtr   = (__ubuf__ float*)pixOutG_.GetPhyAddr();
        __ubuf__ float* pixOutBPtr   = (__ubuf__ float*)pixOutB_.GetPhyAddr();
        __ubuf__ float* lastCumsumPtr = (__ubuf__ float*)lastCumsum_.GetPhyAddr();
        __ubuf__ float* bgColorPtr   = (__ubuf__ float*)bgColorUb_.GetPhyAddr();
        asc_vf_call<FwdBgCompose>(AscendC::Simt::Dim3(THREAD_NUM),
            pixOutRPtr, pixOutGPtr, pixOutBPtr, lastCumsumPtr, bgColorPtr, calPixel_);
    }

    // ===== 阶段 4.6：alpha 计算（每 tile 一次，批循环结束后）=====
    // lastCumsum_ 已被批循环回退改写为 s_K，此处按 tile 计算一次 alpha = 1 - T_K。
    // 必须在批循环之外（批内 lastCumsum_ 为非终态，按批计算会得到中间态 alpha）。
    {
        __ubuf__ float *lastCumsumPtr = (__ubuf__ float *)lastCumsum_.GetPhyAddr();
        __ubuf__ float *alphaPtr = (__ubuf__ float *)alpha_.GetPhyAddr();
        asc_vf_call<FwdAlphaOut>(AscendC::Simt::Dim3(THREAD_NUM), lastCumsumPtr, alphaPtr, calPixel_);
    }

    // ===== 阶段 5：六路写回（V → MTE3，§8）=====
    // error 输出 = Kahan 补偿项数学真值 0（spec.yaml math_semantics.formula：
    // error = np.zeros(...)，精确算术下补偿项恒零；golden.py:133 逐像素与 0 比对，
    // stat_rel_err 对零 golden 的有效容差仅 ~1e-10，fp32 残差不可暴露）。error_ 区段
    // 在批循环内承载 Kahan 补偿跨批状态（T4 批界不重置，VF 末尾写回、下批首读），
    // tile 计算完成后状态不再消费，写回前清零输出
    Duplicate(error_, (float)0.0, (int32_t)calPixel_);
    SetFlag<HardEvent::V_MTE3>(vMte3Id_);
    WaitFlag<HardEvent::V_MTE3>(vMte3Id_);
    CopyOutTile(tileColorRGm, tileColorGGm, tileColorBGm, tileDepthGm, tileLastCumsumGm, tileErrorGm, tileLastIdsGm,
                tileAlphaGm);
}

// -----------------------------------------------------------------------------
/**
 * @brief 在等待当前 VF 前，将下一批高斯预取到另一组 UB 缓冲区并切换读槽。
 * @param[in] next 下一批在排序列表中的起始下标。
 * @param[in] tileEnd 当前 tile 在排序列表中的结束下标（不含）。
 * @param[in,out] useAlt 当前批是否使用第二槽，返回时切换到另一槽。
 *
 * 发起预取后，在判断早停前等待 MTE2_V，确保即使提前结束也能安全复用缓冲区。
 */
__aicore__ inline void CalcRenderFwdClipLastidsKernel::PrefetchNextBatch(
    int64_t next, int64_t tileEnd, bool& useAlt)
{
    if (next < tileEnd) {
        const int64_t remaining = tileEnd - next;
        const int64_t nextSize = remaining < KERNEL_GS_PER_BATCH ? remaining : KERNEL_GS_PER_BATCH;
        if (useAlt) {
            PrefetchBatch(next, nextSize, gsAttrBatchUb_, gsIdsBatchUb_);
        } else {
            PrefetchBatch(next, nextSize, gsAttrBatchAltUb_, gsIdsBatchAltUb_);
        }
        WaitFlag<HardEvent::MTE2_V>(mte2VId_);
    }
    useAlt = !useAlt;
}

/**
 * @brief 在当前批 VF 混色期间，将下一批高斯的 ID 和属性预取到另一组 UB 缓冲区。
 * @param[in] start 下一批在排序列表 gsIdsGm_ 中的起始下标。
 * @param[in] batchSize 下一批的有效 ID 数，范围为 [1, KERNEL_GS_PER_BATCH]。
 * @param[out] attrUb 按排序列表顺序存放高斯属性，每行占 GS_ATTR_STRIDE 个 float。
 * @param[out] idsUb 暂存从 start 开始连续搬入的 batchSize 个 ID，供 Scalar 间接寻址。
 *
 * 沿用 !179 前的搬运逻辑，参考 !135 的 GatherBatch。先通过 MTE2_S 等待 ID 就绪，
 * 再由 Scalar 按 ID 逐行发起属性搬运。函数末尾发送 MTE2_V 事件，调用方在批尾
 * 等待该事件后才能读取或复用预取缓冲区，即使当前批触发 tile 早停也需完成等待。
 */
__aicore__ inline void CalcRenderFwdClipLastidsKernel::PrefetchBatch(
    int64_t start, int64_t batchSize, LocalTensor<float>& attrUb, LocalTensor<int64_t>& idsUb)
{
    DataCopyExtParams idsCopy{1, static_cast<uint32_t>(batchSize * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> idsPad{false, 0, 0, 0};
    DataCopyPad(idsUb, gsIdsGm_[start], idsCopy, idsPad);
    SetFlag<HardEvent::MTE2_S>(mte2SId_);
    WaitFlag<HardEvent::MTE2_S>(mte2SId_);

    for (int64_t b = 0; b < batchSize; ++b) {
        const int64_t id = idsUb.GetValue(static_cast<uint32_t>(b));
        const uint32_t dst = static_cast<uint32_t>(b * GS_ATTR_STRIDE);
        // 与首批 LoadGaussianBatch 保持一致。负 ID 映射到第 0 行，越界或空表填零。
        const int64_t row = id < 0 ? 0 : id;
        if (row >= nGauss_) {
            Duplicate(attrUb[dst], 0.0f, static_cast<int32_t>(GS_ATTR_STRIDE));
            continue;
        }
        const int64_t src = row * NUM_GS_ATTRIBUTES;
        if (row + 1 == nGauss_) {
            // 末行只有 40 B 可读，按实际长度搬入，避免 64 B 定长搬运越过张量末尾。
            DataCopyExtParams tailCopy{1, static_cast<uint32_t>(NUM_GS_ATTRIBUTES * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> tailPad{false, 0, 0, 0};
            DataCopyPad(attrUb[dst], gsGm_[src], tailCopy, tailPad);
        } else {
            // 非末行按 UB 行跨度搬运。额外读入的列不作为高斯属性使用。
            DataCopy(attrUb[dst], gsGm_[src], static_cast<int64_t>(GS_ATTR_STRIDE));
        }
    }
    SetFlag<HardEvent::MTE2_V>(mte2VId_);
}

// -----------------------------------------------------------------------------
// CopyOutTile — 六路 8 段定长写回（Kernel.md §8；每 tile 一次，V_MTE3 事件后）：
// 恒单路径 dense（各 1024 元素 = 4KB，32B 倍数），无条件全量覆写（空 tile P1 全零行、
// tile 早停 P4 不跳过写回）；末尾 SetFlag<MTE3_MTE2> 为跨 tile 串行点补充令牌
// （写回完成才允许下一 tile 覆写单 buffer，§6）。
// -----------------------------------------------------------------------------
__aicore__ inline void
CalcRenderFwdClipLastidsKernel::CopyOutTile(GlobalTensor<float> &colorRGm, GlobalTensor<float> &colorGGm,
                                            GlobalTensor<float> &colorBGm, GlobalTensor<float> &depthGm,
                                            GlobalTensor<float> &lastCumsumGm, GlobalTensor<float> &errorGm,
                                            GlobalTensor<int32_t> &lastIdsGm, GlobalTensor<float> &alphaGm)
{
    DataCopy(colorRGm[0],     pixOutR_,    calPixel_);   // R 平面 tile 行（三平面分存单张量）
    DataCopy(colorGGm[0],     pixOutG_,    calPixel_);   // G 平面
    DataCopy(colorBGm[0],     pixOutB_,    calPixel_);   // B 平面
    DataCopy(depthGm[0],      pixOutD_,    calPixel_);
    DataCopy(lastCumsumGm[0], lastCumsum_, calPixel_);   // ln 域累积透射率 s_K
    DataCopy(errorGm[0],      error_,     calPixel_);    // Kahan 补偿项（数学真值 0，阶段 5 写回前清零）
    DataCopy(lastIdsGm[0],    lastIds_,   calPixel_);    // int32 逐像素最后贡献索引（T2）
    DataCopy(alphaGm[0], alpha_, calPixel_);             // 逐像素 alpha = 1 - T_K（一等输出）
    SetFlag<HardEvent::MTE3_MTE2>(mte3Mte2Id_);          // 跨 tile 串行点（§6）
}

// -----------------------------------------------------------------------------
// Kernel 入口（Kernel.md §1；11 形参与 Interface.md「kernel 入口形参」及 OpDef
// 签名顺序一致；SIMT 单分支无模板分发，入口为单实例直通；workspace = 0 占位形参
// 不消费）。TPipe 必须在 kernel 入口声明、经指针传入（T6：UB bus error 264 修复）。
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void calc_render_fwd_clip_lastids(GM_ADDR gs, GM_ADDR tileCoords, GM_ADDR offsets,
                                                                   GM_ADDR gsIds, GM_ADDR bgColor, GM_ADDR color,
                                                                   GM_ADDR depth, GM_ADDR lastCumsum, GM_ADDR error,
                                                                   GM_ADDR lastIds, GM_ADDR alpha, GM_ADDR workspace,
                                                                   GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);   // 纯 AIV（SIMT asc_simt/VF），无 Cube
    SetAtomicNone();                                  // 无原子写（核间 tile 互斥分区）
    TPipe pipe;                                       // T6：TPipe 必须在 kernel 入口声明
    REGISTER_TILING_DEFAULT(CalcRenderFwdClipLastidsTilingData);
    GET_TILING_DATA_WITH_STRUCT(CalcRenderFwdClipLastidsTilingData, tilingData, tiling);
    if (tilingData.tileNum == 0) {                    // P0：空 tile 列表占位返回（T9）
        return;
    }
    if (tilingData.ubSize - DCACHE_RESERVED < UB_LAYOUT_BYTES) {   // 容量校验兜底（非契约平台，T4）
        return;
    }
    CalcRenderFwdClipLastidsKernel op;
    op.Init(gs, tileCoords, offsets, gsIds, bgColor, color, depth, lastCumsum, error, lastIds, alpha, &tilingData,
            &pipe);
    op.loopProcess();
}
