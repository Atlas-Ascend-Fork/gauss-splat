/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// kernels/fused_ssim_backward/op_kernel/arch35/fused_ssim_backward.h
//
// FusedSsimBackwardKernel：AIV_ONLY RegBase kernel 类，消费 forward 保存的导数图 v_mu1 / v_mu2 / v_s12 / v_s11
//   （v_mu1 = s 对 mu1 的导数系数，mu1 = G(x)；v_mu2 = s 对 mu2 的导数系数，mu2 = G(y)；
//    v_s12 = s 对 s12 的导数系数，s12 = G(x·y)；v_s11 = s 对 s11 的导数系数，s11 = G(x²)，
//    与 s22 = G(y²) 相同，实现含公共因子 2，即 2·∂s/∂s11 = 2·∂s/∂s22；四图均已乘 M / D_safe 归一化）
//
//   worker 模型：V = GetBlockNum() × GetSubBlockNum()（AIV_ONLY 下即 GetBlockNum()），
//               v = GetBlockIdx()；展平 R = B·C·H 行按行带均分（差 ≤ 1 行，与 forward 共享几何），
//               halo 可跨 worker 边界但不跨 (b,c) 平面；每个输出像素只由一个 worker 写回，不使用原子加、无跨 worker 归约。
//               尾部 tile 均衡：每 worker 在自己的行带内自选均匀步长 th_v ≤ TH（与 forward 同法）。
//   跨 worker 同步：无。不使用 SyncAll，空闲 worker（begin ≥ end）执行 PipeBarrier<PIPE_ALL>() 后直接返回。
//   UB：6 个单缓冲 TBuf（不使用 TQue），手动同步；用户 workspace = 0。
//     ubPatch_ [L,P]   v_mu1 → v_mu2 → v_s12 → v_s11 四张系数图依次复用（覆写前需等前一次 V 读取结束）；实际只用前 rows + K − 1 行
//     ubH_     [4L,A]  伴随滤波结果 G(v_mu1) / G(v_mu2) / G(v_s12) / G(v_s11)（每平面只用前 rows 行；平面行距仍为 L·A）
//     ubX_     [TH,A]  x 内部行（无 halo）        ubY_ [TH,A]  y 内部行
//     ubO_     [2TH,A] dx 平面 [0,TH·A) + dy 平面 [TH·A,2·TH·A)
//     ubC_     [128]   weight[0..16) / grad_score[16] / scale 行 [64,128)
//   同步：跨流水线依赖用 SetFlag / WaitFlag（eventID 在 Init 中经 AllocEventID 一次性分配，
//         kernel 生命周期内复用）；arch35 上连续 VF 由硬件保序，VF 链中间不加 PipeBarrier<PIPE_V>。
//   数据流（先垂直后水平）：
//     系数图处理（MTE2 → V）：MTE2 系数图 patch 载入（×4，共用 ubPatch_）→ V 垂直 halo 置零（每张图一次，
//          垂直原地会覆写 [0,rows) 中的顶部 halo 行）→ V 原地垂直伴随（row[r] ← Σ g[i]·row[r+i]，r ∈ [0,rows)）→
//          V 水平伴随（仅 rows 行，Gather 索引滤波；宽度 P→A，零填充规则不变）→ ubH_ 第 i 平面
//          第 4 张图（v_s11）DMA 入队后，X / Y 内部行 DMA 与 G(v_s11) 的 VF 重叠（独立缓冲 ubX_ / ubY_）
//     合成与缩放（V）：链式合成 + 标量缩放（BackwardEpilogueVf：读 ubH_ 的 G(v_mu1..v_s11) / ubX_ / ubY_，
//          dxu / dyu 全在寄存器；仅 dx / dy 写 ubO_）
//     写回（MTE3）：dx / dy 写回（各独立一次 DataCopyPad，只写本 worker 负责矩形的有效列）
//     初始化：weight / grad_score 搬入 ubC_ → ScaleVf 广播 scale = grad_score 行（每 worker 一次）
// =============================================================================

#ifndef FUSED_SSIM_BACKWARD_KERNEL_H_
#define FUSED_SSIM_BACKWARD_KERNEL_H_

#include "kernel_operator.h"
#include "fused_ssim_backward_vf.h"

using namespace AscendC;

class FusedSsimBackwardKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR weight, GM_ADDR v_mu1, GM_ADDR v_mu2,
                                GM_ADDR v_s12, GM_ADDR v_s11, GM_ADDR grad_score, GM_ADDR dx, GM_ADDR dy,
                                const FusedSsimBackwardTilingData& td, AscendC::TPipe* pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessTile(int64_t plane, int32_t rowStart, int32_t colStart, int32_t rows, int32_t cols);
    __aicore__ inline void LoadFieldPatch(const AscendC::GlobalTensor<float>& fieldGm, int64_t plane, int32_t rowStart,
                                          int32_t rows, int32_t colStart);
    __aicore__ inline void LoadInteriorRows(const AscendC::GlobalTensor<float>& imgGm,
                                            AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, int64_t plane,
                                            int32_t rowStart, int32_t rows, int32_t colStart, int32_t cols);
    __aicore__ inline void CopyOutGradient(const AscendC::GlobalTensor<float>& outGm, int64_t plane, int32_t rowStart,
                                           int32_t colStart, int32_t rows, int32_t cols, int32_t planeOffset);
    template <int K>
    __aicore__ inline void RunHorizontalFieldVf(bool interior, __ubuf__ float* patchAddr, __ubuf__ float* cAddr,
                                                __ubuf__ float* horizontalAddr, int32_t rows, int32_t left,
                                                int32_t loaded);

    // ─── 命名常量（对齐粒度 / 缓冲数量；与 host 侧 fused_ssim_backward.cpp 中常量含义一致，
    //     但 kernel 为独立编译单元）───
    static constexpr uint32_t kUbAlignFloats = 64;       // 64 float = 256 B：全部 UB 偏移与行 pitch 的对齐单位
    static constexpr uint32_t kWeightLen = 16;           // weight[16]
    static constexpr uint32_t kUbConstFloats = 128;      // 常量区 ubC_（128 float）：weight 抽头 64 + grad_score / scale 行 64
    static constexpr uint32_t kHorizontalPlaneNum = 4;   // 水平伴随平面数（G(v_mu1) / G(v_mu2) / G(v_s12) / G(v_s11)）
    static constexpr uint32_t kOutputPlaneNum = 2;       // dx / dy 输出平面数
    static constexpr uint32_t kCoefMapNum = 4;           // 系数图数（v_mu1 / v_mu2 / v_s12 / v_s11，依次复用 ubPatch_）
    static constexpr uint32_t kFloatsPerDataBlock = 8;   // 32 B datablock 内的 float 数

    // ─── GM 绑定（GlobalTensor<T>::operator[] 取元素索引，非字节）───
    AscendC::TPipe* pipe_ = nullptr;
    AscendC::GlobalTensor<float> xGm_, yGm_, weightGm_, gradScoreGm_;
    AscendC::GlobalTensor<float> fieldGm_[kCoefMapNum];   // v_mu1, v_mu2, v_s12, v_s11（按 i = 0..3 依次载入同一 patch 缓冲）
    AscendC::GlobalTensor<float> dxGm_, dyGm_;
    // ─── UB：6 个单缓冲 TBuf（不使用 TQue 与裸指针）───
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubPatch_, ubH_, ubX_, ubY_, ubO_, ubC_;
    // ─── eventID：Init 中经 pipe_->AllocEventID<HardEvent::XXX>() 分配（每类型至多 8 个事件 ID）───
    //    分配表：MTE2_V {evConst, evPatch, evXY}；V_MTE2 {evPatchWar, evXYWar}；V_MTE3 {evVMte3}；MTE3_V {evMte3V} ───
    int32_t evConst_ = 0;     // MTE2_V：初始化写 ubC_ 后由 V 读取（写后读）
    int32_t evPatch_ = 0;     // MTE2_V：系数图 patch 载入 → 水平伴随 VF（写后读）
    int32_t evXY_ = 0;        // MTE2_V：X / Y 内部行载入 → 合成与缩放 VF（写后读）
    int32_t evPatchWar_ = 0;  // V_MTE2：系数图 VF 读完 ubPatch_ → 下次 MTE2 覆写（读后写，图间 + tile 间）
    int32_t evXYWar_ = 0;     // V_MTE2：合成 VF 读完 ubX_ / ubY_ → 下次 MTE2 覆写（读后写，tile 间）
    int32_t evVMte3_ = 0;     // V_MTE3：合成 VF 写完 ubO_ → MTE3 读取（写后读）
    int32_t evMte3V_ = 0;     // MTE3_V：MTE3 读完 ubO_ → 下次 V 覆写（读后写，tile 间）
    // ─── 派生标量（VF 调用时按值传入，VF 内禁止访问对象级成员）───
    uint32_t H_ = 0, W_ = 0, windowSize_ = 0, tileH_ = 0, tileW_ = 0;
    uint32_t planes_ = 0, R_ = 0, r_ = 0, A_ = 0, P_ = 0, L_ = 0, V_ = 0, v_ = 0, begin_ = 0, end_ = 0;
    uint32_t tileHv_ = 0;                    // 每 worker 均匀步长 th_v = ceil(band / ceil(band / TH)) ≤ TH（尾部 tile 均衡）
    int32_t left_ = 0, loaded_ = 0;          // 当前宽度 tile 的水平 halo 起点 / 已载入列数
    uint32_t tileIdx_ = 0, tileTotal_ = 0;   // 本 worker tile 序号 / 总数（首 / 末轮判定）
};

// ---------------------------------------------------------------------------
// Init()：GM 绑定 → 标量派生 → TBuf InitBuffer → eventID AllocEventID → tile 计数
// ---------------------------------------------------------------------------
__aicore__ inline void FusedSsimBackwardKernel::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR weight, GM_ADDR v_mu1, GM_ADDR v_mu2, GM_ADDR v_s12, GM_ADDR v_s11,
    GM_ADDR grad_score, GM_ADDR dx, GM_ADDR dy,
    const FusedSsimBackwardTilingData& td, AscendC::TPipe* pipe)
{
    pipe_ = pipe;
    // 1. GM 绑定（8 输入 + 2 输出；GlobalTensor<T>::operator[] 取元素索引，非字节）
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weight));
    fieldGm_[0].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_mu1));
    fieldGm_[1].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_mu2));
    fieldGm_[2].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_s12));
    fieldGm_[3].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_s11));
    gradScoreGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_score));
    dxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dx));
    dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dy));
    // 2. 标量派生；A / P 为 64 float 的倍数 ⇒ 全部 UB 偏移与行 pitch 32B 对齐
    H_ = td.H;
    W_ = td.W;
    windowSize_ = td.windowSize;
    tileH_ = td.tileH;
    tileW_ = td.tileW;
    planes_ = td.B * td.C;
    R_ = planes_ * H_;                                                         // 展平行数
    r_ = windowSize_ / 2U;
    A_ = (tileW_ + kUbAlignFloats - 1U) / kUbAlignFloats * kUbAlignFloats;             // CeilDiv(TW, 64) * 64
    P_ = (tileW_ + windowSize_ - 1U + kUbAlignFloats - 1U) / kUbAlignFloats * kUbAlignFloats;  // CeilDiv(TW + K − 1, 64) * 64
    L_ = tileH_ + windowSize_ - 1U;                                            // patch 行数（含垂直 halo）
    V_ = GetBlockNum() * GetSubBlockNum();                                     // AIV_ONLY 下 = GetBlockNum()；禁止硬编码
    v_ = GetBlockIdx();                                                        // A5 上已含 sub-block，勿再乘 GetSubBlockNum()
    const uint32_t q = R_ / V_;
    const uint32_t rem = R_ % V_;
    begin_ = v_ * q + ((v_ < rem) ? v_ : rem);                                 // 行带均分，差 ≤ 1 行
    end_ = begin_ + q + ((v_ < rem) ? 1U : 0U);
    // 尾部 tile 均衡（与 forward 同法）：每 worker 行带 band 内自选步长，tile 行数尽量均匀（≤ tileH_，UB 仍按 TH 分配）
    {
        const uint32_t band = end_ - begin_;
        const uint32_t rowTiles = (band + tileH_ - 1U) / tileH_;
        tileHv_ = (rowTiles == 0U) ? tileH_ : (band + rowTiles - 1U) / rowTiles;
    }
    // 3. TBuf InitBuffer（不使用 TQue；字节数 = float 数 × 4；6 个 buffer 的总和由 host 侧 TH 闭式保证 ≤ UB）
    pipe_->InitBuffer(ubPatch_, L_ * P_ * sizeof(float));                      // ubPatch_：v_mu1 / v_mu2 / v_s12 / v_s11 共用 patch [L, P]
    pipe_->InitBuffer(ubH_, kHorizontalPlaneNum * L_ * A_ * sizeof(float));    // ubH_：G(v_mu1) / G(v_mu2) / G(v_s12) / G(v_s11)，4 平面 [4L, A]
    pipe_->InitBuffer(ubX_, tileH_ * A_ * sizeof(float));                      // ubX_：x 内部行 [TH, A]
    pipe_->InitBuffer(ubY_, tileH_ * A_ * sizeof(float));                      // ubY_：y 内部行 [TH, A]
    pipe_->InitBuffer(ubO_, kOutputPlaneNum * tileH_ * A_ * sizeof(float));    // ubO_：dx 平面 [0, TH·A) + dy 平面 [TH·A, 2·TH·A)
    pipe_->InitBuffer(ubC_, kUbConstFloats * sizeof(float));                   // ubC_：常量区 128 float
    // 4. eventID：经 AllocEventID 分配（不使用 FetchEventID：FetchEventID 不占用事件 ID，同类型连续调用返回同一
    //    物理 ID，而 evPatchWar_/evXYWar_ 与 evPatch_/evXY_ 可能同时处于未决状态）。
    //    Init 一次性分配、kernel 生命周期内复用，不逐 tile 分配 / 释放
    evConst_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());      // 初始化 ubC_
    evPatch_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());      // 系数图 patch 载入 → 水平伴随 VF（写后读）
    evXY_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());         // X / Y 内部行载入 → 合成与缩放 VF（写后读）
    evPatchWar_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());   // 读后写：ubPatch_（图间 + tile 间）
    evXYWar_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());      // 读后写：ubX_ / ubY_（tile 间）
    evVMte3_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());      // 写后读：ubO_
    evMte3V_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());      // 读后写：ubO_（tile 间）
    // 5. tile 总数（纯标量预扫描，仅供 ProcessTile 判定首 / 末轮；循环结构与 Process() 一致）
    tileIdx_ = 0;
    tileTotal_ = 0;
    for (uint32_t plane = begin_ / H_; plane < (end_ + H_ - 1U) / H_; ++plane) {
        const uint32_t segBegin = (begin_ > plane * H_) ? (begin_ - plane * H_) : 0U;
        const uint32_t segEnd = (end_ - plane * H_ < H_) ? (end_ - plane * H_) : H_;
        for (uint32_t rowStart = segBegin; rowStart < segEnd; rowStart += tileHv_) {
            tileTotal_ += (W_ + tileW_ - 1U) / tileW_;
        }
    }
}

// ---------------------------------------------------------------------------
// Process()：空闲 worker 退出 → 初始化（常量区 + scale）→ 主循环（plane / rowStart / xloop）
// ---------------------------------------------------------------------------
__aicore__ inline void FusedSsimBackwardKernel::Process()
{
    // ───── 空闲 worker（R < V，如 1×1×1×1）：不搬入常量区、不进入 tile 循环，无同步义务；统一排空后返回 ─────
    if (begin_ >= end_) {
        PipeBarrier<PIPE_ALL>();
        return;
    }
    // ───── 初始化：weight[16] / grad_score[0] 搬入 ubC_（每 worker 一次）─────
    DataCopyExtParams wParams;
    wParams.blockCount = 1;                                             // weight[16]：blockCount = 1，blockLen = 64 B
    wParams.blockLen = kWeightLen * sizeof(float);
    wParams.srcStride = 0;
    wParams.dstStride = 0;
    wParams.rsv = 0;                                                    // rsv 显式补 0
    DataCopyPadExtParams<float> wPad{false, 0, 0, 0.0f};
    DataCopyPad(ubC_.Get<float>()[FusedSsimBackwardVf::kUbCWeightSlot], weightGm_[0], wParams, wPad);   // MTE2 写 ubC_[0..16)
    DataCopyExtParams sParams;                                          // 标量位置：blockLen = 4 B（字节级）
    sParams.blockCount = 1;
    sParams.blockLen = sizeof(float);
    sParams.srcStride = 0;
    sParams.dstStride = 0;
    sParams.rsv = 0;
    DataCopyPad(ubC_.Get<float>()[FusedSsimBackwardVf::kUbCGradScoreSlot], gradScoreGm_[0], sParams, wPad);  // grad_score[0] → ubC_[16]
    SetFlag<HardEvent::MTE2_V>(evConst_);
    WaitFlag<HardEvent::MTE2_V>(evConst_);                              // 写后读：MTE2 写 ubC_ → V 读
    __ubuf__ float* cAddr = reinterpret_cast<__ubuf__ float*>(ubC_.Get<float>().GetPhyAddr());
    asc_vf_call<FusedSsimBackwardVf::ScaleVf<float>>(cAddr, cAddr + FusedSsimBackwardVf::kUbCScaleRowSlot);   // V 写 ubC_ 的 scale 行 [64, 128)
    // ubC_ 常驻使用至 Process 结束
    // ───── 主循环：先按 (b,c) 平面边界切段，段内按 TH 分高度 tile，再按 TW 分宽度 tile ─────
    for (uint32_t plane = begin_ / H_; plane < (end_ + H_ - 1U) / H_; ++plane) {
        const uint32_t segBegin = (begin_ > plane * H_) ? (begin_ - plane * H_) : 0U;    // max(begin − plane·H, 0)
        const uint32_t segEnd = (end_ - plane * H_ < H_) ? (end_ - plane * H_) : H_;     // min(end − plane·H, H)
        for (uint32_t rowStart = segBegin; rowStart < segEnd; rowStart += tileHv_) {
            const uint32_t rows = (tileHv_ < segEnd - rowStart) ? tileHv_ : (segEnd - rowStart);
            for (uint32_t xloop = 0; xloop < (W_ + tileW_ - 1U) / tileW_; ++xloop) {
                const uint32_t colStart = xloop * tileW_;
                const uint32_t cols = (tileW_ < W_ - colStart) ? tileW_ : (W_ - colStart);
                ProcessTile(static_cast<int64_t>(plane), static_cast<int32_t>(rowStart),
                            static_cast<int32_t>(colStart), static_cast<int32_t>(rows), static_cast<int32_t>(cols));
            }
        }
    }
    // 无跨 worker 同步：所有 tile 处理完后 kernel 直接返回（末 tile 已跳过最后一次读后写 Set，每个 eventID 的 Set / Wait 严格成对）
}

// ---------------------------------------------------------------------------
// ProcessTile()：单个 tile 的完整处理（系数图载入与伴随滤波 → 合成与缩放 → 梯度写回）；
// 同步点由各 UB 缓冲的读写依赖推导
// ---------------------------------------------------------------------------
__aicore__ inline void FusedSsimBackwardKernel::ProcessTile(int64_t plane, int32_t rowStart, int32_t colStart,
                                                            int32_t rows, int32_t cols)
{
    const bool first = (tileIdx_ == 0);
    const bool last = (tileIdx_ + 1 == tileTotal_);
    const int32_t r = static_cast<int32_t>(r_);
    const int32_t pitchP = static_cast<int32_t>(P_);
    const int32_t patchRows = rows + static_cast<int32_t>(windowSize_) - 1;   // 实际需要的 patch 行数（≤ L_）
    const int32_t height = static_cast<int32_t>(H_);
    __ubuf__ float* patchAddr = reinterpret_cast<__ubuf__ float*>(ubPatch_.Get<float>().GetPhyAddr());
    __ubuf__ float* hAddr = reinterpret_cast<__ubuf__ float*>(ubH_.Get<float>().GetPhyAddr());
    __ubuf__ float* xAddr = reinterpret_cast<__ubuf__ float*>(ubX_.Get<float>().GetPhyAddr());
    __ubuf__ float* yAddr = reinterpret_cast<__ubuf__ float*>(ubY_.Get<float>().GetPhyAddr());
    __ubuf__ float* oAddr = reinterpret_cast<__ubuf__ float*>(ubO_.Get<float>().GetPhyAddr());
    __ubuf__ float* cAddr = reinterpret_cast<__ubuf__ float*>(ubC_.Get<float>().GetPhyAddr());
    const int32_t planeStride = static_cast<int32_t>(L_) * static_cast<int32_t>(A_);     // ubH_ 的平面行距 L·A
    // 垂直 halo 置零区间：patch 行 pr 对应图像行 rowStart + pr − r；GM 中存在的行区间为 [localTop, validEnd)
    const int32_t localTop = (rowStart >= r) ? 0 : (r - rowStart);                                // max(rowStart−r,0)−rowStart+r
    // rowStart + rows + r 以 int64 计算后再比较 / 收窄，避免 H 接近 INT32_MAX 时有符号溢出
    const bool rowsFit = (static_cast<int64_t>(rowStart) + rows + r) <= static_cast<int64_t>(height);
    const int32_t validEnd = rowsFit ? (rows + 2 * r) : (height - rowStart + r);
    // 系数图处理（MTE2 → V）：四张系数图依次「载入 → 原地垂直 → 水平伴随」，i = 0..3 对应 v_mu1, v_mu2, v_s12, v_s11；ubPatch_ 单缓冲复用
    for (int32_t i = 0; i < static_cast<int32_t>(kCoefMapNum); ++i) {
        // ubPatch_ 重新分配为 {v_mu1, v_mu2, v_s12, v_s11}[i] 的 patch
        if (i > 0 || !first) {
            WaitFlag<HardEvent::V_MTE2>(evPatchWar_);                     // 读后写：前一张图 / 上 tile 末张图的 V 读取结束后，本张图 MTE2 才能覆写
        }
        LoadFieldPatch(fieldGm_[i], plane, rowStart, rows, colStart);     // MTE2 写 ubPatch_（同时刷新 left_ / loaded_）
        SetFlag<HardEvent::MTE2_V>(evPatch_);                             // 写后读：MTE2 写 ubPatch_ → V 读
        if (i == static_cast<int32_t>(kCoefMapNum) - 1) {                  // 最后一张图：X / Y 内部行 DMA 与 G(v_s11) 的 VF 重叠
            if (!first) {
                WaitFlag<HardEvent::V_MTE2>(evXYWar_);                    // 读后写：上 tile 合成 VF 读完 ubX_ / ubY_ → 本 tile MTE2 覆写
            }
            LoadInteriorRows(xGm_, ubX_, plane, rowStart, rows, colStart, cols);   // MTE2 写 ubX_
            LoadInteriorRows(yGm_, ubY_, plane, rowStart, rows, colStart, cols);   // MTE2 写 ubY_
            SetFlag<HardEvent::MTE2_V>(evXY_);                            // 写后读：MTE2 写 ubX_ / ubY_ → V 读
        }
        WaitFlag<HardEvent::MTE2_V>(evPatch_);                            // 写后读：MTE2 写 ubPatch_ → V 读
        // （V）行尾清零：DMA 只写每行 [0, CeilAlign(loaded, 8))，先把 [CeilAlign(loaded, 8), P) 尾部列置零，
        //   使 VerticalFieldVf 的全宽读取不含未初始化数据；tailStart >= P 时整次跳过
        const int32_t tailStart = (loaded_ + 7) / 8 * 8;                  // CeilAlign(loaded, 8)：DMA 写入区右边界
        if (tailStart < static_cast<int32_t>(P_)) {
            asc_vf_call<FusedSsimBackwardVf::ZeroPatchTailVf<float>>(
                patchAddr, static_cast<uint16_t>(patchRows), loaded_, static_cast<uint16_t>(P_));
        }
        // （V）垂直 halo 置零（每张图一次）：原地垂直会覆写 patch 行 [0,rows)（其中含顶部 halo 行），
        //   故每张图在垂直前都把 GM 中不存在的行 [0,localTop) 与 [validEnd,patchRows) 重新置零；
        //   [patchRows,L) 既不被 DMA 写入也不被垂直 / 水平 VF 读取，无需置零
        //   注：localTop / validEnd 与上 tile 的 V 读同流水（硬件保序），且与 DMA 写入区间 [localTop,validEnd) 不相交
        // 标量守卫：本 tile 在图像顶部 / 底部没有缺失 halo 行时跳过对应 ZeroBufferVf 启动
        if (localTop > 0) {
            asc_vf_call<FusedSsimBackwardVf::ZeroBufferVf<float>>(
                patchAddr, static_cast<uint16_t>(static_cast<uint32_t>(localTop) * P_ / kUbAlignFloats));   // [0, localTop)
        }
        if (validEnd < patchRows) {
            asc_vf_call<FusedSsimBackwardVf::ZeroBufferVf<float>>(
                patchAddr + validEnd * pitchP,
                static_cast<uint16_t>(static_cast<uint32_t>(patchRows - validEnd) * P_ / kUbAlignFloats));  // [validEnd, patchRows)
        }
        // （V）原地垂直伴随：patch[r] ← Σ_t g[t]·patch[r+t]，r ∈ [0,rows)；读 r..r+K−1、写第 r 行（原地安全）
        asc_vf_call<FusedSsimBackwardVf::VerticalFieldVf<float>>(
            patchAddr, cAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(P_),
            static_cast<uint16_t>(windowSize_));
        // （V）水平伴随（仅 rows 行，读 ubPatch_ / ubC_，写 ubH_ 第 i 平面；宽度 P→A，零填充规则不变）
        // 索引复用：按编译期 K 特化调用水平伴随 VF（chunk 外循环 + K 个索引张量复用）；其余 K 走运行时通用版本
        const bool interior = (left_ == 0) && (loaded_ == static_cast<int32_t>(tileW_ + windowSize_ - 1U));
        __ubuf__ float* hDst = hAddr + i * planeStride;
        switch (windowSize_) {
            case 1U: RunHorizontalFieldVf<1>(interior, patchAddr, cAddr, hDst, rows, left_, loaded_); break;
            case 3U: RunHorizontalFieldVf<3>(interior, patchAddr, cAddr, hDst, rows, left_, loaded_); break;
            case 5U: RunHorizontalFieldVf<5>(interior, patchAddr, cAddr, hDst, rows, left_, loaded_); break;
            case 7U: RunHorizontalFieldVf<7>(interior, patchAddr, cAddr, hDst, rows, left_, loaded_); break;
            case 9U: RunHorizontalFieldVf<9>(interior, patchAddr, cAddr, hDst, rows, left_, loaded_); break;
            case 11U: RunHorizontalFieldVf<11>(interior, patchAddr, cAddr, hDst, rows, left_, loaded_); break;
            case 13U: RunHorizontalFieldVf<13>(interior, patchAddr, cAddr, hDst, rows, left_, loaded_); break;
            case 15U: RunHorizontalFieldVf<15>(interior, patchAddr, cAddr, hDst, rows, left_, loaded_); break;
            default:
                if (interior) {
                    asc_vf_call<FusedSsimBackwardVf::HorizontalFieldInteriorVf<float>>(
                        patchAddr, cAddr, hDst, static_cast<uint16_t>(rows), static_cast<uint16_t>(P_),
                        static_cast<uint16_t>(A_), static_cast<uint16_t>(windowSize_), loaded_);
                } else {
                    asc_vf_call<FusedSsimBackwardVf::HorizontalFieldVf<float>>(
                        patchAddr, cAddr, hDst, static_cast<uint16_t>(rows), static_cast<uint16_t>(P_),
                        static_cast<uint16_t>(A_), static_cast<uint16_t>(windowSize_), left_, loaded_);
                }
                break;
        }
        if (!(i == static_cast<int32_t>(kCoefMapNum) - 1 && last)) {
            SetFlag<HardEvent::V_MTE2>(evPatchWar_);                      // 为下一张图 / 下一 tile 首张图的 MTE2 覆写放行（末轮跳过 Set）
        }
    }
    // （V）链式合成 + 缩放：读 ubH_（G(v_mu1..v_s11)）/ ubX_ / ubY_ / ubC_，写 ubO_
    if (!first) {
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);                            // 读后写：上 tile MTE3 读完 ubO_ → 本 tile V 覆写
    }
    WaitFlag<HardEvent::MTE2_V>(evXY_);                                   // 写后读：MTE2 写 ubX_ / ubY_ → V 读
    // 此时 6 个 TBuf（ubPatch_ / ubH_ / ubX_ / ubY_ / ubO_ / ubC_）全部占用
    asc_vf_call<FusedSsimBackwardVf::BackwardEpilogueVf<float>>(
        hAddr, xAddr, yAddr, cAddr + FusedSsimBackwardVf::kUbCScaleRowSlot, oAddr,
        static_cast<uint16_t>(rows), static_cast<uint16_t>(tileH_),
        static_cast<uint16_t>(L_), static_cast<uint16_t>(A_));
    if (!last) {
        SetFlag<HardEvent::V_MTE2>(evXYWar_);                             // 为下一 tile 的 MTE2 覆写 ubX_ / ubY_ 放行（末轮跳过 Set）
    }
    // （MTE3）写回 dx / dy：只写本 worker 负责的矩形 [rowStart, rowStart+rows) × [colStart, colStart+cols)
    SetFlag<HardEvent::V_MTE3>(evVMte3_);
    WaitFlag<HardEvent::V_MTE3>(evVMte3_);                                // 写后读：V 写 ubO_ → MTE3 读（所有计算完成后、第一次 CopyOut 之前）
    CopyOutGradient(dxGm_, plane, rowStart, colStart, rows, cols, 0);                     // dx ← ubO_[0]
    CopyOutGradient(dyGm_, plane, rowStart, colStart, rows, cols,
                    static_cast<int32_t>(tileH_) * static_cast<int32_t>(A_));             // dy ← ubO_[TH·A]（MTE3 同流水顺序执行）
    if (!last) {
        SetFlag<HardEvent::MTE3_V>(evMte3V_);                             // 为下一 tile V 覆写 ubO_ 放行（末轮跳过 Set）
    }
    ++tileIdx_;
}

// ---------------------------------------------------------------------------
// RunHorizontalFieldVf<K>()：按编译期窗口大小分派水平伴随 VF（内部列 / 边界列）
// ---------------------------------------------------------------------------
template <int K>
__aicore__ inline void FusedSsimBackwardKernel::RunHorizontalFieldVf(bool interior, __ubuf__ float* patchAddr,
                                                                     __ubuf__ float* cAddr, __ubuf__ float* horizontalAddr,
                                                                     int32_t rows, int32_t left, int32_t loaded)
{
    if (interior) {
        asc_vf_call<FusedSsimBackwardVf::HorizontalFieldInteriorKVf<K, float>>(
            patchAddr, cAddr, horizontalAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(P_),
            static_cast<uint16_t>(A_), loaded);
    } else {
        // 边界列按 5 个抽头一组拆成连续 VF（避免 good 掩码寄存器溢出），VF 间硬件保序
        asc_vf_call<FusedSsimBackwardVf::HorizontalFieldKVfGroup<K, 0, float>>(
            patchAddr, cAddr, horizontalAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(P_),
            static_cast<uint16_t>(A_), left, loaded);
        if constexpr (K > 5) {
            asc_vf_call<FusedSsimBackwardVf::HorizontalFieldKVfGroup<K, 1, float>>(
                patchAddr, cAddr, horizontalAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(P_),
                static_cast<uint16_t>(A_), left, loaded);
        }
        if constexpr (K > 10) {
            asc_vf_call<FusedSsimBackwardVf::HorizontalFieldKVfGroup<K, 2, float>>(
                patchAddr, cAddr, horizontalAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(P_),
                static_cast<uint16_t>(A_), left, loaded);
        }
    }
}

// ---------------------------------------------------------------------------
// LoadFieldPatch()：单张系数图 patch 载入（MTE2）；裁剪到本平面 [0,H)×[0,W)，halo 不跨平面；
// 同时刷新当前宽度 tile 的 left_ / loaded_（水平 VF 形参）。
// DataCopyPad 参数（srcStride 字节 / dstStride 32B 块 / isPad = false / rsv = 0）
// ---------------------------------------------------------------------------
__aicore__ inline void FusedSsimBackwardKernel::LoadFieldPatch(const AscendC::GlobalTensor<float>& fieldGm,
                                                               int64_t plane, int32_t rowStart, int32_t rows,
                                                               int32_t colStart)
{
    const int32_t r = static_cast<int32_t>(r_);
    const int32_t h = static_cast<int32_t>(H_);
    const int32_t w = static_cast<int32_t>(W_);
    const int32_t top = (rowStart - r > 0) ? (rowStart - r) : 0;                                   // max(rowStart − r, 0)
    // 裁剪比较与 bottom / colEnd 的计算提升为 int64，确认 ≤ H / W 后再收窄为 int32
    const int64_t rowEnd = static_cast<int64_t>(rowStart) + rows + r;
    const int32_t bottom = (rowEnd < static_cast<int64_t>(h)) ? static_cast<int32_t>(rowEnd) : h;   // min(rowStart + rows + r, H)
    const int32_t colBegin = (colStart - r > 0) ? (colStart - r) : 0;                               // max(colStart − r, 0)
    const int64_t colEnd64 = static_cast<int64_t>(colStart) + static_cast<int64_t>(tileW_) + r;
    const int32_t colEnd = (colEnd64 < static_cast<int64_t>(w)) ? static_cast<int32_t>(colEnd64) : w;  // min(colStart + TW + r, W)
    left_ = (colStart - r > 0) ? 0 : (r - colStart);                                                // left = max(r − colStart, 0)
    loaded_ = colEnd - colBegin;                                                                    // 水平 VF 的 cols
    DataCopyExtParams patchParams;
    patchParams.blockCount = static_cast<uint16_t>(bottom - top);                                   // 逐行搬运，≤ 4095
    patchParams.blockLen = static_cast<uint32_t>(loaded_ * sizeof(float));                          // 字节级
    patchParams.srcStride = static_cast<int64_t>(w - loaded_) * static_cast<int64_t>(sizeof(float)); // GM 侧：字节
    // UB 侧：32B datablock（8 float）gap = 行 pitch 块数 − 本块占用块数（块占用 = CeilAlign(len, 8)）
    patchParams.dstStride = static_cast<int64_t>(P_) / kFloatsPerDataBlock -
                            (static_cast<int64_t>(loaded_) + kFloatsPerDataBlock - 1) / kFloatsPerDataBlock;
    patchParams.rsv = 0;                                                                            // rsv 显式补 0
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0.0f};                                       // isPad = false：DMA 不填尾部，[CeilAlign(loaded, 8), P) 由 ZeroPatchTailVf 置零
    const int64_t gmRow = static_cast<int64_t>(plane) * h + top;                                    // 元素索引
    const int64_t gmOff = gmRow * w + colBegin;
    // MTE2 写 ubPatch_（目的起始行 (top − rowStart + r) · P，为 64 float 的倍数 ⇒ 32B 对齐）
    DataCopyPad(ubPatch_.Get<float>()[static_cast<int64_t>(top - rowStart + r) * P_], fieldGm[gmOff],
                patchParams, padParams);
}

// ---------------------------------------------------------------------------
// LoadInteriorRows()：X / Y 内部行搬入（MTE2；无 halo：邻域贡献已由 G(·) 处理），只需 rows 行
// ---------------------------------------------------------------------------
__aicore__ inline void FusedSsimBackwardKernel::LoadInteriorRows(
    const AscendC::GlobalTensor<float>& imgGm, AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, int64_t plane,
    int32_t rowStart, int32_t rows, int32_t colStart, int32_t cols)
{
    DataCopyExtParams rowParams;
    rowParams.blockCount = static_cast<uint16_t>(rows);                                 // 逐行搬运
    rowParams.blockLen = static_cast<uint32_t>(cols * sizeof(float));                   // 字节级
    rowParams.srcStride = static_cast<int64_t>(W_ - cols) * static_cast<int64_t>(sizeof(float));   // GM 侧：字节
    // UB 侧：32B datablock（8 float）gap = A 的块数 − 本块占用块数（块占用 = CeilAlign(cols, 8)）
    rowParams.dstStride = static_cast<int64_t>(A_) / kFloatsPerDataBlock -
                          (static_cast<int64_t>(cols) + kFloatsPerDataBlock - 1) / kFloatsPerDataBlock;
    rowParams.rsv = 0;
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0.0f};                           // [cols, A) 不被 DMA 覆盖；尾部 lane 不写回
    const int64_t gmOff = (static_cast<int64_t>(plane) * H_ + rowStart) * W_ + colStart;  // 元素索引
    DataCopyPad(buf.Get<float>()[0], imgGm[gmOff], rowParams, padParams);
}

// ---------------------------------------------------------------------------
// CopyOutGradient()：梯度写回（MTE3）；ubO_ 的指定平面 → GM 中本 worker 负责的矩形（只写有效列）
// ---------------------------------------------------------------------------
__aicore__ inline void FusedSsimBackwardKernel::CopyOutGradient(const AscendC::GlobalTensor<float>& outGm,
                                                               int64_t plane, int32_t rowStart, int32_t colStart,
                                                               int32_t rows, int32_t cols, int32_t planeOffset)
{
    DataCopyExtParams outParams;
    outParams.blockCount = static_cast<uint16_t>(rows);                                 // 逐行写出
    outParams.blockLen = static_cast<uint32_t>(cols * sizeof(float));                   // 只写有效列（字节）
    // UB 侧：32B datablock（8 float）gap = A 的块数 − 本块占用块数（块占用 = CeilAlign(cols, 8)）
    outParams.srcStride = static_cast<int64_t>(A_) / kFloatsPerDataBlock -
                          (static_cast<int64_t>(cols) + kFloatsPerDataBlock - 1) / kFloatsPerDataBlock;
    outParams.dstStride = static_cast<int64_t>(W_ - cols) * static_cast<int64_t>(sizeof(float));   // GM 侧：字节
    outParams.rsv = 0;
    const int64_t gmOff = (static_cast<int64_t>(plane) * H_ + rowStart) * W_ + colStart;  // 元素索引
    DataCopyPad(outGm[gmOff], ubO_.Get<float>()[planeOffset], outParams);
}

#endif // FUSED_SSIM_BACKWARD_KERNEL_H_
