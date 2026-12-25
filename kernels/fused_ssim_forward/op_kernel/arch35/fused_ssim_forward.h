/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// kernels/fused_ssim_forward/op_kernel/arch35/fused_ssim_forward.h
//
// FusedSsimForwardKernel<HAS_MASK>：AIV_ONLY RegBase kernel 类
//
//   worker 模型：V = GetBlockNum() × GetSubBlockNum()（AIV_ONLY 下即 GetBlockNum()），
//               v = GetBlockIdx()；展平 R = B·C·H 行按行带均分（差 ≤ 1 行），
//               halo 可跨 worker 边界但不跨 (b,c) 平面；每个输出像素唯一归属一个 worker，不使用原子加。
//   UB：单缓冲 TBuf（禁止 TQue），手动同步；无 mask 时 ubM_ / ubMP_ 不分配、mask DMA 不发起。
//   同步：跨流水 RAW / WAR 用 SetFlag / WaitFlag（eventID 经 AllocEventID 占用式分配，Init 一次性获取）；
//         arch35 连续 VF 硬件保序，VF 链中间不加 PipeBarrier<PIPE_V>；
//         跨 worker 归约：
//           有 mask 时先做 D 预扫：各 worker 累加 mask partial → PipeBarrier<PIPE_ALL> → SyncAll<true>()；
//           所有 worker 发布 Σ(M·s) partial → PipeBarrier<PIPE_ALL> → SyncAll<true>() → worker 0 归约。
//   数据流：
//     [仅 HAS_MASK] D 预扫：各 worker 预扫自己负责行的 mask 累加 D partial → workspace 第 1 组
//         → SyncAll<true>() → 各 worker 按 worker 号固定顺序累加 V 个 partial 得 D 与 invD
//         （invD = D>0 ? 1/D : 0；无 mask 时 invD = 1/N，N = B·C·H·W）
//     tile 循环（每个 tile）：
//       1  V     垂直 halo 置零（仅 GM 中不存在的行）
//       2  MTE2  X / Y patch 载入（裁剪到本平面 [0,H)×[0,W)）
//       3  V     水平 5 矩滤波（Reg::Gather 取 halo；内部列 tile 走 InteriorVf；仅处理本 tile 有效列 ceil(cols/64) 个 chunk）
//       4  MTE2  mask tile 载入（仅 HAS_MASK；与步骤 3 重叠）
//       5  V     mask 净化（仅 HAS_MASK；无效值置 0，不计数）
//       6  V     垂直滤波 + SSIM + 导数 × (M / D_safe)
//                （M 为净化后的 mask，无 mask 时 M 恒为 1；D_safe = D>0 ? D : 1；写 ubO_，累加 Σ(M·s) partial）
//       7  MTE3  v_mu1 / v_mu2 / v_s12 / v_s11 写回（只写本 tile 负责矩形的有效列）
//     tile 循环后：各 worker 发布 64 lane partial 到 workspace 中互不重叠的行
//         → 全流水 PipeBarrier<PIPE_ALL> → SyncAll<true>()
//     worker 0：workspace → ubR_ → lane 级累加 → 64 lane 求和 → score = Σ(M·s)·invD
// =============================================================================

#ifndef FUSED_SSIM_FORWARD_KERNEL_H_
#define FUSED_SSIM_FORWARD_KERNEL_H_

#include "kernel_operator.h"
#include "fused_ssim_forward_vf.h"

using namespace AscendC;

template <bool HAS_MASK>
class FusedSsimForwardKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR weight, GM_ADDR mask, GM_ADDR score,
                                GM_ADDR v_mu1, GM_ADDR v_mu2, GM_ADDR v_s12, GM_ADDR v_s11, GM_ADDR workspace,
                                const FusedSsimForwardTilingData& td, AscendC::TPipe* pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessTile(int64_t plane, int32_t rowStart, int32_t colStart, int32_t rows, int32_t cols);
    __aicore__ inline void CopyInPatch(int64_t plane, int32_t rowStart, int32_t rows, int32_t colStart);
    __aicore__ inline void CopyInMask(int64_t plane, int32_t rowStart, int32_t rows, int32_t colStart, int32_t cols);
    __aicore__ inline void CopyOutTile(int64_t plane, int32_t rowStart, int32_t rows, int32_t colStart, int32_t cols);
    __aicore__ inline void Phase0Process();
    __aicore__ inline void Phase1Process();
    __aicore__ inline void Phase2Process();
    template <int K>
    __aicore__ inline void RunHorizontalVf(bool interior, __ubuf__ float* xAddr, __ubuf__ float* yAddr,
                                           __ubuf__ float* wAddr, __ubuf__ float* hAddr, int32_t rows, int32_t left,
                                           int32_t loaded, int32_t liveCols);

    // ─── 命名常量（对齐粒度 / 缓冲数量 / 尺寸；与 host 侧 *_tiling.h 常量语义一致，但为独立编译单元）───
    static constexpr uint32_t kUbAlignFloats = 64;       // 64 float = 256 B：全部 UB 偏移与行 pitch 的对齐单位
    static constexpr uint32_t kWeightLen = 16;           // weight[16]
    static constexpr uint32_t kUbWeightFloats = 64;      // ubW_：weight 16 + 补零 48
    static constexpr uint32_t kHorizontalPlaneNum = 5;   // 水平 5 矩平面数（X, Y, X², Y², X·Y）
    static constexpr uint32_t kOutputPlaneNum = 4;       // v_mu1 / v_mu2 / v_s12 / v_s11 输出平面数
    static constexpr uint32_t kScalarRowNum = 3;         // ubS_ 的标量行数：score / D / invD
    static constexpr uint32_t kMaskStatRowNum = 2;       // ubMP_ 行数：mask D partial 行 + lane 累加临时行
    static constexpr uint32_t kMaxWorkerNum = 64;        // workspace 布局 V ≤ 64（与 host 侧 kMaxBlockDim 一致）
    static constexpr uint32_t kPartialFloats = 64;       // 每 worker 的 64 lane partial 行宽
    static constexpr uint32_t kFloatsPerDataBlock = 8;   // 32 B datablock 内的 float 数
    static constexpr uint32_t kDataBlockBytes = 32;      // DataCopyPad datablock 字节数

    // ─── GM 绑定（GlobalTensor<T>::operator[] 取元素索引，非字节）───
    AscendC::TPipe* pipe_ = nullptr;
    AscendC::GlobalTensor<float> xGm_, yGm_, weightGm_, maskGm_, scoreGm_;
    // 导数图 GM 绑定：v_mu1（s 对 mu1=G(x)）/ v_mu2（s 对 mu2=G(y)）/ v_s12（s 对 s12=G(x·y)）/ v_s11（s 对 s11=G(x²)，含公共因子 2）
    AscendC::GlobalTensor<float> vMu1Gm_, vMu2Gm_, vS12Gm_, vS11Gm_;
    AscendC::GlobalTensor<float> scratchGm_;     // 用户 workspace（[(1 + hasMask) × V, 64] float）
    // ─── UB：单缓冲 TBuf（禁止 TQue 与裸指针）；无 mask 8 个、有 mask 10 个 ───
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubX_, ubY_, ubW_, ubH_, ubO_, ubP_, ubR_, ubS_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubM_, ubMP_;   // 仅 HAS_MASK 时 InitBuffer
    // ─── eventID：Init 中经 pipe_->AllocEventID<HardEvent::XXX>() 占用式获取（每类型最多 8 个）───
    //    占用表：MTE2_V {evW_, evXY_, evMask_, evWs_}；V_MTE2 {evVXY_, evVMask_}；
    //           V_MTE3 {evVMte3_, evOut_}；MTE3_V {evMte3V_, evPub_} ───
    int32_t evW_ = 0;       // MTE2_V：初始化 weight 搬入 ubW_ → V 读
    int32_t evXY_ = 0;      // MTE2_V：patch 搬入 ubX_/ubY_ → 水平 VF 读（RAW）
    int32_t evMask_ = 0;    // MTE2_V：mask 搬入 ubM_ → V 读（RAW，仅 HAS_MASK）
    int32_t evVXY_ = 0;     // V_MTE2：水平 VF 读完 ubX_/ubY_ → 下 tile MTE2 覆写（WAR）
    int32_t evVMask_ = 0;   // V_MTE2：V 读完 ubM_ → 下 tile MTE2 覆写（WAR，仅 HAS_MASK）
    int32_t evVMte3_ = 0;   // V_MTE3：V 写 ubO_ → MTE3 读（RAW）/ 发布 ubP_、ubMP_ → MTE3 读（RAW）
    int32_t evMte3V_ = 0;   // MTE3_V：上 tile MTE3 读完 ubO_ → 本 tile V 覆写（WAR）
    int32_t evWs_ = 0;      // MTE2_V：workspace 读入 ubR_ → V 读（RAW，D 预扫与最终归约）
    int32_t evPub_ = 0;     // MTE3_V：发布阶段 MTE3 读完 ubP_ → 归约阶段 V 覆写（WAR）
    int32_t evOut_ = 0;     // V_MTE3：归约阶段 V 写 ubS_ → MTE3 读 score（RAW）
    // ─── 派生标量（VF 调用时按值传入，VF 内禁止访问对象级成员）───
    uint32_t B_ = 0, C_ = 0, H_ = 0, W_ = 0, windowSize_ = 0, tileH_ = 0, tileW_ = 0;
    uint32_t planes_ = 0, R_ = 0, r_ = 0, A_ = 0, P_ = 0, L_ = 0, V_ = 0, v_ = 0, begin_ = 0, end_ = 0;
    uint32_t tileHv_ = 0;                    // 每 worker 在行带内的均匀 tile 步长 = ceil(band / ceil(band / tileH)) ≤ tileH
    int32_t left_ = 0, loaded_ = 0;          // 水平 VF 参数：left = patch 内有效列 0 的左偏移（左 halo 列数），loaded = 已载入列数
    uint32_t tileIdx_ = 0, tileTotal_ = 0;   // 本 worker tile 序号 / 总数（首 / 末轮判定）
    float nPixels_ = 0.0f;                   // N = B·C·H·W（int64 → float；无 mask 统计发布 D = N）
};

// ---------------------------------------------------------------------------
// Init()：GM 绑定 → 标量派生 → TBuf InitBuffer → eventID AllocEventID → tile 计数
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR weight, GM_ADDR mask, GM_ADDR score,
    GM_ADDR v_mu1, GM_ADDR v_mu2, GM_ADDR v_s12, GM_ADDR v_s11,
    GM_ADDR workspace, const FusedSsimForwardTilingData& td, AscendC::TPipe* pipe)
{
    pipe_ = pipe;
    // 1. GM 绑定（GlobalTensor<T>::operator[] 取元素索引，非字节）
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weight));
    scoreGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(score));
    vMu1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_mu1));
    vMu2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_mu2));
    vS12Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_s12));
    vS11Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_s11));
    scratchGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));   // 用户 workspace
    if constexpr (HAS_MASK) {
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mask));       // 无 mask 实例不绑定
    }
    // 2. 标量派生；A / P 为 64 float 的倍数 ⇒ 全部 UB 偏移与行 pitch 32B 对齐
    B_ = td.B;
    C_ = td.C;
    H_ = td.H;
    W_ = td.W;
    windowSize_ = td.windowSize;
    tileH_ = td.tileH;
    tileW_ = td.tileW;
    planes_ = B_ * C_;
    R_ = planes_ * H_;                                                         // 展平行数
    r_ = windowSize_ / 2;
    A_ = (tileW_ + kUbAlignFloats - 1U) / kUbAlignFloats * kUbAlignFloats;             // CeilDiv(TW, 64) * 64
    P_ = (tileW_ + windowSize_ - 1U + kUbAlignFloats - 1U) / kUbAlignFloats * kUbAlignFloats;  // CeilDiv(TW + K − 1, 64) * 64
    L_ = tileH_ + windowSize_ - 1U;                                            // patch 行数（含垂直 halo）
    V_ = GetBlockNum() * GetSubBlockNum();                                     // AIV_ONLY 下 = GetBlockNum()；禁止硬编码
    v_ = GetBlockIdx();                                                        // A5 上已含 sub-block，勿再乘 GetSubBlockNum()
    const uint32_t q = R_ / V_;
    const uint32_t rem = R_ % V_;
    begin_ = v_ * q + ((v_ < rem) ? v_ : rem);                                 // 行带均分，差 ≤ 1 行
    end_ = begin_ + q + ((v_ < rem) ? 1U : 0U);
    // 尾部 tile 均衡：每 worker 行带 band 内自选步长，tile 行数尽量均匀（≤ tileH_，UB 仍按 TH 分配）
    {
        const uint32_t band = end_ - begin_;
        const uint32_t rowTiles = (band + tileH_ - 1U) / tileH_;
        tileHv_ = (rowTiles == 0U) ? tileH_ : (band + rowTiles - 1U) / rowTiles;
    }
    nPixels_ = static_cast<float>(static_cast<int64_t>(planes_) * static_cast<int64_t>(H_) *
                                  static_cast<int64_t>(W_));                    // N = B·C·H·W（int64 → float）
    // 3. TBuf InitBuffer（禁止 TQue；字节数 = float 数 × 4；无 mask 时 ubM_ / ubMP_ 不分配）
    pipe_->InitBuffer(ubX_, L_ * P_ * sizeof(float));
    pipe_->InitBuffer(ubY_, L_ * P_ * sizeof(float));
    pipe_->InitBuffer(ubW_, kUbWeightFloats * sizeof(float));
    pipe_->InitBuffer(ubH_, kHorizontalPlaneNum * L_ * A_ * sizeof(float));
    pipe_->InitBuffer(ubO_, kOutputPlaneNum * tileH_ * A_ * sizeof(float));
    pipe_->InitBuffer(ubP_, kPartialFloats * sizeof(float));
    pipe_->InitBuffer(ubR_, kMaxWorkerNum * kPartialFloats * sizeof(float));
    pipe_->InitBuffer(ubS_, kScalarRowNum * kPartialFloats * sizeof(float));
    if constexpr (HAS_MASK) {
        pipe_->InitBuffer(ubM_, tileH_ * A_ * sizeof(float));
        pipe_->InitBuffer(ubMP_, kMaskStatRowNum * kPartialFloats * sizeof(float));
    }
    // 4. eventID：经 AllocEventID 占用式获取（禁止 FetchEventID：其不占用事件 ID，同类型连续调用返回同一
    //    物理 ID，而 evVXY_/evVMask_ 与 evXY_/evMask_ 两两在同一时刻可能同时未决）。
    //    Init 一次性 Alloc、kernel 生命周期内复用，不逐 tile 分配 / 释放
    evW_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());      // 初始化 weight 搬入 ubW_
    evXY_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());     // patch 搬入 ubX_/ubY_ → 水平 VF（RAW）
    evMask_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());   // mask 搬入 ubM_ → V（RAW；无 mask 实例不使用）
    evWs_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());     // workspace 读入 ubR_ → V（RAW）
    evVXY_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());    // 水平 VF 读完 ubX_/ubY_ → 下 tile 覆写（WAR）
    evVMask_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());  // V 读完 ubM_ → 下 tile 覆写（WAR；无 mask 实例不使用）
    evVMte3_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());  // V 写 ubO_ / ubP_ / ubMP_ → MTE3 读（RAW）
    evOut_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());    // 归约阶段 V 写 ubS_ → MTE3 读（RAW）
    evMte3V_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());  // 上 tile MTE3 读完 ubO_ → 本 tile V 覆写（WAR）
    evPub_ = static_cast<int32_t>(pipe_->AllocEventID<HardEvent::MTE3_V>());    // 发布阶段 MTE3 读完 ubP_ → 归约阶段 V 覆写（WAR）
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
// Process()：初始化 → tile 主循环 → 发布 partial + SyncAll → worker 0 归约
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::Process()
{
    __ubuf__ float* wAddr = reinterpret_cast<__ubuf__ float*>(ubW_.Get<float>().GetPhyAddr());
    __ubuf__ float* pAddr = reinterpret_cast<__ubuf__ float*>(ubP_.Get<float>().GetPhyAddr());
    __ubuf__ float* sAddr = reinterpret_cast<__ubuf__ float*>(ubS_.Get<float>().GetPhyAddr());
    // ───── 初始化：载入 weight、清零 partial（空闲 worker 也执行）─────
    DataCopyExtParams wParams;
    wParams.blockCount = 1;                                             // weight[16]：blockCount = 1，blockLen = 64 B
    wParams.blockLen = kWeightLen * sizeof(float);
    wParams.srcStride = 0;
    wParams.dstStride = 0;
    wParams.rsv = 0;                                                    // rsv 显式补 0
    DataCopyPadExtParams<float> wPad{false, 0, 0, 0.0f};
    DataCopyPad(ubW_.Get<float>(), weightGm_[0], wParams, wPad);        // MTE2 写 ubW_[0..16)
    SetFlag<HardEvent::MTE2_V>(evW_);
    WaitFlag<HardEvent::MTE2_V>(evW_);                                  // 等待 MTE2 写完 ubW_（RAW）
    // weight[16..64) 置 0（抽头循环上界 ≤ 15，防御）；掩码写 48 lane，不越过 ubW_ 的 64 float 边界
    asc_vf_call<FusedSsimForwardVf::ZeroBufferMaskedVf<float>>(
        wAddr + kWeightLen, kUbWeightFloats - kWeightLen);
    asc_vf_call<FusedSsimForwardVf::ZeroBufferVf<float>>(pAddr, static_cast<uint16_t>(1));   // V 写 ubP_
    if constexpr (HAS_MASK) {
        __ubuf__ float* mpAddr = reinterpret_cast<__ubuf__ float*>(ubMP_.Get<float>().GetPhyAddr());
        asc_vf_call<FusedSsimForwardVf::ZeroBufferVf<float>>(mpAddr, static_cast<uint16_t>(kMaskStatRowNum));
    }
    // 以下缓冲在 Process 全程常驻：ubW_、ubP_（以及有 mask 时的 ubMP_）
    // ───── invD 准备：无 mask 用 1/N；有 mask 走 D 预扫（含 SyncAll 同步，空闲 worker 也参与）─────
    if constexpr (HAS_MASK) {
        Phase0Process();
    } else {
        asc_vf_call<FusedSsimForwardVf::UnmaskedInvNVf<float>>(sAddr + 2 * kPartialFloats, nPixels_);
    }
    // ───── tile 主循环：先按 (b,c) 平面边界切段，段内按 tileH 分高度 tile，再按 tileW 分宽度 tile ─────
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
    // 空闲 worker：tileTotal_ = 0，主循环体不执行，ubP_ / ubMP_ 保持初始化时的置零值
    // ───── tile 循环后：发布 partial → SyncAll → worker 0 归约 ─────
    Phase1Process();                                                    // 所有 worker（含空闲 worker）
    if (v_ == 0) {
        Phase2Process();                                                // 仅 worker 0
    }
}

// ---------------------------------------------------------------------------
// ProcessTile()：处理单个 tile（步骤 1 ~ 7），同步点由各 UB 缓冲的读写依赖推导
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::ProcessTile(int64_t plane, int32_t rowStart,
                                                                      int32_t colStart, int32_t rows, int32_t cols)
{
    const bool first = (tileIdx_ == 0);
    const bool last = (tileIdx_ + 1 == tileTotal_);
    const int32_t r = static_cast<int32_t>(r_);
    const int32_t pitchP = static_cast<int32_t>(P_);
    const int32_t patchRows = rows + static_cast<int32_t>(windowSize_) - 1;   // 实际需要的 patch 行数（≤ L_）
    const int32_t height = static_cast<int32_t>(H_);
    __ubuf__ float* xAddr = reinterpret_cast<__ubuf__ float*>(ubX_.Get<float>().GetPhyAddr());
    __ubuf__ float* yAddr = reinterpret_cast<__ubuf__ float*>(ubY_.Get<float>().GetPhyAddr());
    __ubuf__ float* hAddr = reinterpret_cast<__ubuf__ float*>(ubH_.Get<float>().GetPhyAddr());
    __ubuf__ float* oAddr = reinterpret_cast<__ubuf__ float*>(ubO_.Get<float>().GetPhyAddr());
    __ubuf__ float* wAddr = reinterpret_cast<__ubuf__ float*>(ubW_.Get<float>().GetPhyAddr());
    __ubuf__ float* pAddr = reinterpret_cast<__ubuf__ float*>(ubP_.Get<float>().GetPhyAddr());
    __ubuf__ float* sAddr = reinterpret_cast<__ubuf__ float*>(ubS_.Get<float>().GetPhyAddr());
    __ubuf__ float* mAddr = nullptr;                                    // 无 mask 实例不使用
    if constexpr (HAS_MASK) {
        mAddr = reinterpret_cast<__ubuf__ float*>(ubM_.Get<float>().GetPhyAddr());
    }
    // 步骤 1（V）：垂直 halo 置零：只写 ubX_/ubY_ 中 GM 不存在的 halo 行 [0, localTop) 与 [validEnd, patchRows)
    //   patch 行 pr 对应图像行 rowStart + pr − r；存活区间 [localTop, validEnd)
    const int32_t localTop = (rowStart >= r) ? 0 : (r - rowStart);                                // max(rowStart−r,0)−rowStart+r
    // rowStart + rows + r 以 int64 计算后再比较 / 收窄，避免 H 接近 INT32_MAX 时有符号溢出
    const bool rowsFit = (static_cast<int64_t>(rowStart) + rows + r) <= static_cast<int64_t>(height);
    const int32_t validEnd = rowsFit ? (rows + 2 * r) : (height - rowStart + r);
    // 标量守卫：本 tile 在图像顶部 / 底部没有缺失 halo 行时跳过对应 ZeroBufferVf 启动
    if (localTop > 0) {
        const uint16_t topBlocks = static_cast<uint16_t>(static_cast<uint32_t>(localTop) * P_ / kUbAlignFloats);
        asc_vf_call<FusedSsimForwardVf::ZeroBufferVf<float>>(xAddr, topBlocks);                    // [0, localTop)
        asc_vf_call<FusedSsimForwardVf::ZeroBufferVf<float>>(yAddr, topBlocks);
    }
    if (validEnd < patchRows) {
        const uint16_t bottomBlocks =
            static_cast<uint16_t>(static_cast<uint32_t>(patchRows - validEnd) * P_ / kUbAlignFloats);
        asc_vf_call<FusedSsimForwardVf::ZeroBufferVf<float>>(xAddr + validEnd * pitchP, bottomBlocks);  // [validEnd, patchRows)
        asc_vf_call<FusedSsimForwardVf::ZeroBufferVf<float>>(yAddr + validEnd * pitchP, bottomBlocks);
    }
    // 步骤 2（MTE2）：X/Y patch 载入（X、Y 一起准备，共用 evXY_）
    if (!first) {
        WaitFlag<HardEvent::V_MTE2>(evVXY_);                            // 等待上 tile 水平 VF 读完 ubX_/ubY_（WAR）
    }
    CopyInPatch(plane, rowStart, rows, colStart);                       // MTE2 写 ubX_ / ubY_
    SetFlag<HardEvent::MTE2_V>(evXY_);
    // 步骤 3（V）：水平 5 矩滤波（读 ubX_/ubY_/ubW_，写 ubH_）
    WaitFlag<HardEvent::MTE2_V>(evXY_);                                 // 等待 MTE2 写完 ubX_/ubY_（RAW）
    const bool interior = (left_ == 0) && (loaded_ == static_cast<int32_t>(tileW_ + windowSize_ - 1U));
    // 索引复用：按编译期 K 特化调用水平 VF（chunk 外循环 + K 个索引张量复用）；其余 K 走运行时通用版本
    switch (windowSize_) {
        case 1U: RunHorizontalVf<1>(interior, xAddr, yAddr, wAddr, hAddr, rows, left_, loaded_, cols); break;
        case 3U: RunHorizontalVf<3>(interior, xAddr, yAddr, wAddr, hAddr, rows, left_, loaded_, cols); break;
        case 5U: RunHorizontalVf<5>(interior, xAddr, yAddr, wAddr, hAddr, rows, left_, loaded_, cols); break;
        case 7U: RunHorizontalVf<7>(interior, xAddr, yAddr, wAddr, hAddr, rows, left_, loaded_, cols); break;
        case 9U: RunHorizontalVf<9>(interior, xAddr, yAddr, wAddr, hAddr, rows, left_, loaded_, cols); break;
        case 11U: RunHorizontalVf<11>(interior, xAddr, yAddr, wAddr, hAddr, rows, left_, loaded_, cols); break;
        case 13U: RunHorizontalVf<13>(interior, xAddr, yAddr, wAddr, hAddr, rows, left_, loaded_, cols); break;
        case 15U: RunHorizontalVf<15>(interior, xAddr, yAddr, wAddr, hAddr, rows, left_, loaded_, cols); break;
        default:
            if (interior) {
                asc_vf_call<FusedSsimForwardVf::HorizontalMomentsInteriorVf<float>>(
                    xAddr, yAddr, wAddr, hAddr, static_cast<uint16_t>(patchRows), static_cast<uint16_t>(L_),
                    static_cast<uint16_t>(P_), static_cast<uint16_t>(A_), static_cast<uint16_t>(windowSize_), loaded_,
                    cols);
            } else {
                asc_vf_call<FusedSsimForwardVf::HorizontalMomentsVf<float>>(
                    xAddr, yAddr, wAddr, hAddr, static_cast<uint16_t>(patchRows), static_cast<uint16_t>(L_),
                    static_cast<uint16_t>(P_), static_cast<uint16_t>(A_), static_cast<uint16_t>(windowSize_), left_,
                    loaded_, cols);
            }
            break;
    }
    if (!last) {
        SetFlag<HardEvent::V_MTE2>(evVXY_);                             // 允许下一 tile 的 MTE2 覆写 ubX_/ubY_（末 tile 不 Set）
    }
    // 步骤 4（MTE2，仅 HAS_MASK）：mask 搬入；在 X/Y 载入后入队，与步骤 3 的水平 VF 重叠
    if constexpr (HAS_MASK) {
        if (!first) {
            WaitFlag<HardEvent::V_MTE2>(evVMask_);                      // 等待上 tile V 读完 ubM_（WAR）
        }
        CopyInMask(plane, rowStart, rows, colStart, cols);               // MTE2 写 ubM_
        SetFlag<HardEvent::MTE2_V>(evMask_);
        // 步骤 5（V）：mask 净化（原地读写 ubM_；无效值置 0，尾部 lane 置 0，不统计 invalid_count）
        WaitFlag<HardEvent::MTE2_V>(evMask_);                           // 等待 MTE2 写完 ubM_（RAW）
        asc_vf_call<FusedSsimForwardVf::SanitizeMaskVf<float>>(
            mAddr, static_cast<uint16_t>(rows), cols, static_cast<uint16_t>(A_));
    }
    // 步骤 6（V）：垂直滤波 + SSIM + 导数 × (M / D_safe)
    //   M 为净化后的 mask（无 mask 时恒为 1），D_safe = D>0 ? D : 1
    //   读 ubH_、(ubM_)、ubP_、ubS_ 的 invD，写 ubO_、ubP_
    // 上一 tile 的 ubO_ 仍被 MTE3 读取：本 tile 在 epilogue 之前不读写 ubO_，
    // 故把 MTE3_V 等待前移到真正第一次写 ubO_ 的 epilogue 之前（垂直 / 水平 / mask 计算与上 tile 写回重叠）
    if (!first) {
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);                          // 等待上 tile MTE3 读完 ubO_（WAR）
    }
    asc_vf_call<FusedSsimForwardVf::ForwardEpilogueVf<HAS_MASK, float>>(
        hAddr, wAddr, mAddr, oAddr, pAddr, sAddr + 2 * kPartialFloats, static_cast<uint16_t>(rows), cols,
        static_cast<uint16_t>(tileH_), static_cast<uint16_t>(L_), static_cast<uint16_t>(A_),
        static_cast<uint16_t>(windowSize_));
    if constexpr (HAS_MASK) {
        if (!last) {
            SetFlag<HardEvent::V_MTE2>(evVMask_);                       // 允许下一 tile 的 MTE2 覆写 ubM_（末 tile 不 Set）
        }
    }
    // 步骤 7（MTE3）：输出写回，只写本 tile 负责矩形 [rowStart, rowStart+rows) × [colStart, colStart+cols)
    SetFlag<HardEvent::V_MTE3>(evVMte3_);
    WaitFlag<HardEvent::V_MTE3>(evVMte3_);                              // 等待 V 写完 ubO_（RAW）
    CopyOutTile(plane, rowStart, rows, colStart, cols);                 // 4 次 MTE3 同流水顺序执行
    if (!last) {
        SetFlag<HardEvent::MTE3_V>(evMte3V_);                           // 允许下一 tile 的 V 覆写 ubO_（末 tile 不 Set）
    }
    ++tileIdx_;
}

// ---------------------------------------------------------------------------
// RunHorizontalVf<K>()：按编译期窗口大小分派水平 VF（内部列 / 边界列）
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
template <int K>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::RunHorizontalVf(bool interior, __ubuf__ float* xAddr,
                                                                         __ubuf__ float* yAddr, __ubuf__ float* wAddr,
                                                                         __ubuf__ float* hAddr, int32_t rows,
                                                                         int32_t left, int32_t loaded,
                                                                         int32_t liveCols)
{
    const uint16_t patchRows = static_cast<uint16_t>(rows + K - 1);   // 实际需要的 patch 行数（≤ L_）
    const uint16_t planeRows = static_cast<uint16_t>(L_);            // ubH_ 平面行距固定为 L_
    if (interior) {
        asc_vf_call<FusedSsimForwardVf::HorizontalMomentsInteriorKVf<K, float>>(
            xAddr, yAddr, wAddr, hAddr, patchRows, planeRows, static_cast<uint16_t>(P_), static_cast<uint16_t>(A_),
            loaded, liveCols);
    } else {
        asc_vf_call<FusedSsimForwardVf::HorizontalMomentsKVf<K, float>>(
            xAddr, yAddr, wAddr, hAddr, patchRows, planeRows, static_cast<uint16_t>(P_), static_cast<uint16_t>(A_),
            left, loaded, liveCols);
    }
}

// ---------------------------------------------------------------------------
// CopyInPatch()：步骤 2（MTE2）patch 载入；X、Y 一起准备、共用 evXY_；裁剪到本平面 [0,H)×[0,W)，
// halo 不跨平面。DataCopyPad 参数（srcStride 字节 / dstStride 32B 块 / rsv=0）
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::CopyInPatch(int64_t plane, int32_t rowStart, int32_t rows,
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
    loaded_ = colEnd - colBegin;                                                                    // 传给水平 VF 的 cols（已载入列数，含右侧 halo）
    DataCopyExtParams patchParams;
    patchParams.blockCount = static_cast<uint16_t>(bottom - top);                                   // 逐行搬运，≤ 4095
    patchParams.blockLen = static_cast<uint32_t>(loaded_ * sizeof(float));                          // 字节级
    patchParams.srcStride = static_cast<int64_t>(w - loaded_) * static_cast<int64_t>(sizeof(float)); // GM 侧：字节
    // UB 侧：32B datablock（8 float）gap = 行 pitch 块数 − 本块占用块数（块占用 = CeilAlign(len, 8)）
    patchParams.dstStride = static_cast<int64_t>(P_) / kFloatsPerDataBlock -
                            (static_cast<int64_t>(loaded_) + kFloatsPerDataBlock - 1) / kFloatsPerDataBlock;
    patchParams.rsv = 0;                                                                            // rsv 显式补 0
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0.0f};                                       // isPad = false：[len, P) 永不读取
    const int64_t gmRow = static_cast<int64_t>(plane) * h + top;                                    // 元素索引
    const int64_t gmOff = gmRow * w + colBegin;
    // MTE2 写 ubX_ / ubY_（目的起始行 (top − rowStart + r) · P，为 64 float 的倍数 ⇒ 32B 对齐）
    DataCopyPad(ubX_.Get<float>()[static_cast<int64_t>(top - rowStart + r) * P_], xGm_[gmOff], patchParams,
                padParams);
    DataCopyPad(ubY_.Get<float>()[static_cast<int64_t>(top - rowStart + r) * P_], yGm_[gmOff], patchParams,
                padParams);
}

// ---------------------------------------------------------------------------
// CopyInMask()：步骤 4（MTE2，仅 HAS_MASK）mask 搬入；广播由标量索引完成，不物化广播张量
//   mask 固定为 [B,1,H,W]，连续存储时 GM 可视图为 [B·H,W]，maskBatch = plane / C = b
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::CopyInMask(int64_t plane, int32_t rowStart, int32_t rows,
                                                                      int32_t colStart, int32_t cols)
{
    // mask 固定为 [B,1,H,W]，GM 视图 [B·H,W]；maskBatch = b = plane / C
    const int32_t maskBatch = static_cast<int32_t>(plane / static_cast<int64_t>(C_));
    const int64_t maskRow = static_cast<int64_t>(maskBatch) * H_ + rowStart;                         // mask GM 视图 [B·H, W]
    DataCopyExtParams maskParams;
    maskParams.blockCount = static_cast<uint16_t>(rows);
    maskParams.blockLen = static_cast<uint32_t>(cols * sizeof(float));
    maskParams.srcStride = static_cast<int64_t>(W_ - cols) * static_cast<int64_t>(sizeof(float));    // GM 侧：字节
    maskParams.dstStride = static_cast<int64_t>(A_) / kFloatsPerDataBlock -
                           (static_cast<int64_t>(cols) + kFloatsPerDataBlock - 1) / kFloatsPerDataBlock;  // UB 侧：32B datablock gap
    maskParams.rsv = 0;
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0.0f};
    // MTE2 写 ubM_：每行实际写入 [0, CeilAlign(cols, 8))（含 dummy）
    DataCopyPad(ubM_.Get<float>(), maskGm_[maskRow * W_ + colStart], maskParams, padParams);
}

// ---------------------------------------------------------------------------
// CopyOutTile()：步骤 7（MTE3）输出写回；ubO_ 的 4 个平面 → v_mu1 / v_mu2 / v_s12 / v_s11 的本 tile 负责矩形
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::CopyOutTile(int64_t plane, int32_t rowStart, int32_t rows,
                                                                      int32_t colStart, int32_t cols)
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
    const int32_t planeFloats = static_cast<int32_t>(tileH_) * static_cast<int32_t>(A_);    // TH·A，32B 对齐
    // MTE3 读 ubO_（4 次目的 GM 地址不重叠，同流水顺序执行，无需 PipeBarrier<PIPE_MTE3>）
    DataCopyPad(vMu1Gm_[gmOff], ubO_.Get<float>()[0], outParams);                       // 平面 0：v_mu1
    DataCopyPad(vMu2Gm_[gmOff], ubO_.Get<float>()[planeFloats], outParams);             // 平面 1：v_mu2
    DataCopyPad(vS12Gm_[gmOff], ubO_.Get<float>()[2 * planeFloats], outParams);         // 平面 2：v_s12
    DataCopyPad(vS11Gm_[gmOff], ubO_.Get<float>()[3 * planeFloats], outParams);         // 平面 3：v_s11
}

// ---------------------------------------------------------------------------
// Phase0Process()（仅 HAS_MASK）：D 预扫
//   主循环前预扫本 worker 负责行的 mask，累加各 lane 的 D partial（广播寻址规则与 CopyInMask 一致）
//   → 发布到 workspace 第 1 组 → SyncAll<true>() → 各 worker 按 worker 号固定顺序累加 V 个 partial 得 D（确定性）
//   → D_safe = D>0 ? D : 1 → invD = D>0 ? 1/D : 0 → 写 ubS_ 行 2
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::Phase0Process()
{
    __ubuf__ float* mAddr = reinterpret_cast<__ubuf__ float*>(ubM_.Get<float>().GetPhyAddr());
    __ubuf__ float* mpAddr = reinterpret_cast<__ubuf__ float*>(ubMP_.Get<float>().GetPhyAddr());
    __ubuf__ float* rAddr = reinterpret_cast<__ubuf__ float*>(ubR_.Get<float>().GetPhyAddr());
    __ubuf__ float* sAddr = reinterpret_cast<__ubuf__ float*>(ubS_.Get<float>().GetPhyAddr());
    uint32_t phase0Idx = 0;
    for (uint32_t plane = begin_ / H_; plane < (end_ + H_ - 1U) / H_; ++plane) {
        const uint32_t segBegin = (begin_ > plane * H_) ? (begin_ - plane * H_) : 0U;
        const uint32_t segEnd = (end_ - plane * H_ < H_) ? (end_ - plane * H_) : H_;
        for (uint32_t rowStart = segBegin; rowStart < segEnd; rowStart += tileHv_) {
            const uint32_t rows = (tileHv_ < segEnd - rowStart) ? tileHv_ : (segEnd - rowStart);
            for (uint32_t xloop = 0; xloop < (W_ + tileW_ - 1U) / tileW_; ++xloop) {
                const uint32_t colStart = xloop * tileW_;
                const uint32_t cols = (tileW_ < W_ - colStart) ? tileW_ : (W_ - colStart);
                if (phase0Idx > 0) {
                    WaitFlag<HardEvent::V_MTE2>(evVMask_);               // 等待上一 tile V 读完 ubM_（WAR）
                }
                CopyInMask(static_cast<int64_t>(plane), static_cast<int32_t>(rowStart),
                           static_cast<int32_t>(rows), static_cast<int32_t>(colStart), static_cast<int32_t>(cols));
                SetFlag<HardEvent::MTE2_V>(evMask_);
                WaitFlag<HardEvent::MTE2_V>(evMask_);                    // 等待 MTE2 写完 ubM_（RAW）
                asc_vf_call<FusedSsimForwardVf::AccumulateMaskVf<float>>(
                    mAddr, mpAddr, static_cast<uint16_t>(rows), static_cast<int32_t>(cols),
                    static_cast<uint16_t>(A_));
                if (phase0Idx + 1U < tileTotal_) {
                    SetFlag<HardEvent::V_MTE2>(evVMask_);                // 允许下一 tile 的 MTE2 覆写 ubM_（末 tile 不 Set）
                }
                ++phase0Idx;
            }
        }
    }
    DataCopyExtParams pubParams;
    pubParams.blockCount = 1;
    pubParams.blockLen = kPartialFloats * sizeof(float);
    pubParams.srcStride = 0;
    pubParams.dstStride = 0;
    pubParams.rsv = 0;
    const int64_t rowBase = static_cast<int64_t>(v_) * kPartialFloats;
    SetFlag<HardEvent::V_MTE3>(evVMte3_);
    WaitFlag<HardEvent::V_MTE3>(evVMte3_);                           // 等待 V 写完 ubMP_（RAW）
    DataCopyPad(scratchGm_[static_cast<int64_t>(V_) * kPartialFloats + rowBase], ubMP_.Get<float>()[0], pubParams);
    PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<true>();                                        // 所有启动的 AIV 必须到达，空闲 worker 也不例外
    DataCopyExtParams wsParams;
    wsParams.blockCount = static_cast<uint16_t>(V_);
    wsParams.blockLen = kPartialFloats * sizeof(float);
    wsParams.srcStride = 0;
    wsParams.dstStride = 0;
    wsParams.rsv = 0;
    DataCopyPadExtParams<float> wsPad{false, 0, 0, 0.0f};
    DataCopyPad(ubR_.Get<float>(), scratchGm_[static_cast<int64_t>(V_) * kPartialFloats], wsParams, wsPad);
    SetFlag<HardEvent::MTE2_V>(evWs_);
    WaitFlag<HardEvent::MTE2_V>(evWs_);                              // 等待 MTE2 写完 ubR_（RAW）
    // lane 级按 worker 编号顺序累加（固定顺序，确定性）→ 64 lane 归约 → D → invD
    asc_vf_call<FusedSsimForwardVf::LaneAccumVf<float>>(rAddr, mpAddr + kPartialFloats, static_cast<uint16_t>(V_));
    AscendC::WholeReduceSum(ubS_.Get<float>()[kPartialFloats], ubMP_.Get<float>()[kPartialFloats],
                            kPartialFloats, 1, 1, 1, 1);
    asc_vf_call<FusedSsimForwardVf::InvDVf<float>>(sAddr + kPartialFloats, sAddr + 2 * kPartialFloats);
}

// ---------------------------------------------------------------------------
// Phase1Process()：发布阶段，所有 worker（含空闲 worker）发布 64 lane partial 并参与硬同步
// workspace 布局 [(1 + hasMask) × V, 64] float 连续存储：第 0 组 Σ(M·s)，第 1 组 D（有 mask 时，来自 D 预扫）
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::Phase1Process()
{
    DataCopyExtParams pubParams;
    pubParams.blockCount = 1;
    pubParams.blockLen = kPartialFloats * sizeof(float);         // 一行 64 float = 256 B
    pubParams.srcStride = 0;
    pubParams.dstStride = 0;                                     // GM 侧：字节，连续存储
    pubParams.rsv = 0;
    const int64_t rowBase = static_cast<int64_t>(v_) * kPartialFloats;   // scratch[v·64]（元素索引）
    // 等待 V 写完 ubP_（最后一个 tile 的步骤 6 或初始化置零）（RAW）
    SetFlag<HardEvent::V_MTE3>(evVMte3_);
    WaitFlag<HardEvent::V_MTE3>(evVMte3_);
    DataCopyPad(scratchGm_[rowBase], ubP_.Get<float>(), pubParams);                                     // scratch[v·64]
    if (v_ == 0) {
        SetFlag<HardEvent::MTE3_V>(evPub_);                      // MTE3 读完 ubP_ 后，归约阶段的 V 才能覆写它；
    }                                                             // 仅 worker 0 执行归约阶段，故只在该 worker 上 Set
    PipeBarrier<PIPE_ALL>();                                     // SyncAll 前显式全排空
    AscendC::SyncAll<true>();                                    // 硬同步：所有启动的 AIV 必须到达，空闲 worker 也不例外
}

// ---------------------------------------------------------------------------
// Phase2Process()：归约阶段，仅 worker 0 执行
//   读回 workspace 第 0 组 → lane 级按 worker 号顺序累加 → 64 lane 求和 → score = Σ(M·s)·invD
// ---------------------------------------------------------------------------
template <bool HAS_MASK>
__aicore__ inline void FusedSsimForwardKernel<HAS_MASK>::Phase2Process()
{
    __ubuf__ float* rAddr = reinterpret_cast<__ubuf__ float*>(ubR_.Get<float>().GetPhyAddr());
    __ubuf__ float* pAddr = reinterpret_cast<__ubuf__ float*>(ubP_.Get<float>().GetPhyAddr());
    __ubuf__ float* sAddr = reinterpret_cast<__ubuf__ float*>(ubS_.Get<float>().GetPhyAddr());
    const uint16_t workers = static_cast<uint16_t>(V_);
    DataCopyExtParams wsParams;
    wsParams.blockCount = static_cast<uint16_t>(V_);         // V 行 × 64 float（≤ 4095）
    wsParams.blockLen = kPartialFloats * sizeof(float);
    wsParams.srcStride = 0;
    wsParams.dstStride = 0;                                  // UB 侧 32B 单位；0 = 下一行紧跟上一行
    wsParams.rsv = 0;
    DataCopyPadExtParams<float> wsPad{false, 0, 0, 0.0f};
    DataCopyPad(ubR_.Get<float>(), scratchGm_[0], wsParams, wsPad);
    SetFlag<HardEvent::MTE2_V>(evWs_);
    WaitFlag<HardEvent::MTE2_V>(evWs_);                      // 等待 MTE2 写完 ubR_（RAW）
    WaitFlag<HardEvent::MTE3_V>(evPub_);                     // 等待发布阶段 MTE3 读完 ubP_，V 才能覆写（WAR）
    // lane 级按 worker 编号顺序累加（固定顺序，确定性）
    asc_vf_call<FusedSsimForwardVf::LaneAccumVf<float>>(rAddr, pAddr, workers);
    // ubS_[0] ← 64 lane 求和；score = Σ · invD（无 mask invD = 1/N；有 mask invD = D>0 ? 1/D : 0）
    AscendC::WholeReduceSum(ubS_.Get<float>()[0], ubP_.Get<float>(), kPartialFloats, 1, 1, 1, 1);
    asc_vf_call<FusedSsimForwardVf::MulScalarVf<float>>(sAddr, sAddr + 2 * kPartialFloats, sAddr);
    SetFlag<HardEvent::V_MTE3>(evOut_);
    WaitFlag<HardEvent::V_MTE3>(evOut_);                     // 等待 V 写完 ubS_（RAW）
    DataCopyExtParams scoreParams;
    scoreParams.blockCount = 1;                              // score[0]
    scoreParams.blockLen = sizeof(float);
    scoreParams.srcStride = 0;
    scoreParams.dstStride = 0;
    scoreParams.rsv = 0;
    DataCopyPad(scoreGm_[0], ubS_.Get<float>()[0], scoreParams);
}

#endif // FUSED_SSIM_FORWARD_KERNEL_H_
