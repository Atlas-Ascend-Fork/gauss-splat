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
// kernels/fused_ssim_backward/op_kernel/arch35/fused_ssim_backward_vf.h
//
// fused_ssim_backward 的全部 __simd_vf__ 向量函数：
// 置零 → 垂直 / 水平伴随滤波（滑动窗口）→ 标量广播 → 链式合成与缩放。
//
//   #  功能                                  VF                              写法来源（与 forward 相同）
//   1  置零（整块 / 行尾）                   ZeroBufferVf / ZeroPatchTailVf  fused_ssim_forward_vf.h #1
//   2  垂直伴随滤波（原地）                  VerticalFieldVf                 本算子新增（先垂直后水平）
//   3  水平伴随滤波（边界列）                HorizontalFieldVf / HorizontalFieldKVfGroup   forward 的 HorizontalMomentsVf（单场）
//   4  水平伴随滤波（内部列）                HorizontalFieldInteriorVf       forward 的 HorizontalMomentsInteriorVf
//   5  标量广播（scale = grad_score）        ScaleVf                         forward 的 ForwardEpilogueVf（invD 广播段）
//   6  链式合成 + 缩放                       BackwardEpilogueVf              forward 的 ForwardEpilogueVf（链式合成段）
//
// 高斯窗对称（g[t] = g[K−1−t]），因此卷积的伴随（转置）等于自身：水平 / 垂直伴随滤波复用 forward 的同一组抽头与
// 同一 MulAddDst 累加写法（水平方向沿用同一 Reg::Gather halo 索引链：Arange → Compares/And → Maxs/Mins
// 钳位 → Gather → Select 置零；垂直方向为原地 LoadAlign 累加）。
//
// VF 编程约束：for 从 0 起；≤ 4 层 for；循环变量 uint16_t；
// 禁止数组；禁止访问对象级成员变量（kernel 侧提取为形参）；禁止运行时 if/else（仅 if constexpr）；
// 由 kernel 侧经 asc_vf_call<Vf<...>> 启动。
//
// 精度：导数图已在前向乘过 1 / D_safe（D_safe = D > 0 ? D : 1，D = ΣM 为 mask 权重和；
// 无 mask 时 M ≡ 1、D_safe = B·C·H·W），反向不再执行除法；scale 直接等于标量 grad_score。
// =============================================================================

#ifndef FUSED_SSIM_BACKWARD_VF_H_
#define FUSED_SSIM_BACKWARD_VF_H_

#include "kernel_operator.h"

namespace FusedSsimBackwardVf {

constexpr int32_t kLaneF32 = 64;                    // b32 RegTensor 的 lane 数 = 256 B / sizeof(float)
// ubC_ 常量区偏移（fused_ssim_backward.h 初始化阶段由 DataCopyPad 写入、ScaleVf 读取；两处共享同一组命名常量）
constexpr int32_t kUbCWeightSlot = 0;               // weight[0..16)
constexpr int32_t kUbCGradScoreSlot = 16;           // grad_score[0]（64 B 偏移，32B 对齐）
constexpr int32_t kUbCScaleRowSlot = 64;            // scale 行 [64, 128)

// ---------------------------------------------------------------------------
// 置零：把 UB 的 [0, blocks*64) float 置零（整 64 lane 块）
// 用于 ubPatch_ 中 GM 不存在的垂直 halo 行（[0, localTop) 与 [validEnd, patchRows)），每张系数图一次
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void ZeroBufferVf(__ubuf__ T* dst, uint16_t blocks)
{
    AscendC::Reg::RegTensor<T> z;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate(z, static_cast<T>(0));
    for (uint16_t b = 0; b < blocks; ++b) {
        AscendC::Reg::StoreAlign(dst + static_cast<int32_t>(b) * kLaneF32, z, full);
    }
}

// ---------------------------------------------------------------------------
// 置零（行尾）：把 ubPatch_ 每行的 [CeilAlign(loaded, 8), pitch) 列置零
// DataCopyPad(isPad=false) 只写 [0, CeilAlign(loaded, 8))，尾部列此前未初始化；
// VerticalFieldVf 按 patchPitch 全宽读取，故载入后先清零尾部列，消除未初始化读取。
// 从 tailStart 所在 chunk（tailStart / 64）开始遍历，跳过全部 lane 都无需置零的前导 chunk；
// kernel 侧在 tailStart >= pitch 时整次跳过本 VF。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void ZeroPatchTailVf(__ubuf__ T* dst, uint16_t rows, int32_t loaded, uint16_t pitch)
{
    AscendC::Reg::RegTensor<T> z;
    AscendC::Reg::RegTensor<int32_t> ix;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg tail;
    AscendC::Reg::Duplicate(z, static_cast<T>(0));
    const int32_t tailStart = (loaded + 7) / 8 * 8;   // CeilAlign(loaded, 8)：DMA 写入区右边界
    const uint16_t firstChunk = static_cast<uint16_t>(tailStart / kLaneF32);
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t chunk = firstChunk; chunk < pitch / kLaneF32; ++chunk) {
            const int32_t base = static_cast<int32_t>(chunk) * kLaneF32;
            AscendC::Reg::Arange(ix, base);
            AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::GE>(tail, ix, tailStart, full);
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(pitch) + base;
            AscendC::Reg::StoreAlign(dst + off, z, tail);
        }
    }
}

// ---------------------------------------------------------------------------
// 垂直伴随滤波（原地）：对 patch 输出行 r ∈ [0, rows)
//   patch[r, :] ← Σ_t g[t] · patch[r + t, :]
// 原地安全：读行 r..r+K−1、写第 r 行，行 r 之后不再被任何输出行 r' > r 读取；
// 全部 K 抽头在寄存器累加完成后再写回（不产生中间 UB 写）；按 64 lane 块、patchPitch 宽度处理。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void VerticalFieldVf(__ubuf__ T* patch, __ubuf__ T* weights, uint16_t rows,
                                        uint16_t patchPitch, uint16_t windowSize)
{
    AscendC::Reg::RegTensor<T> total, v, w;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t chunk = 0; chunk < patchPitch / kLaneF32; ++chunk) {
            AscendC::Reg::Duplicate(total, static_cast<T>(0));
            for (uint16_t tap = 0; tap < windowSize; ++tap) {
                const int32_t inOff = static_cast<int32_t>(row + tap) * static_cast<int32_t>(patchPitch) +
                                      static_cast<int32_t>(chunk) * kLaneF32;
                AscendC::Reg::LoadAlign(v, patch + inOff);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(w, weights + tap);
                AscendC::Reg::MulAddDst(total, v, w, full);
            }
            const int32_t outOff = static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch) +
                                   static_cast<int32_t>(chunk) * kLaneF32;
            AscendC::Reg::StoreAlign(patch + outOff, total, full);
        }
    }
}

// ---------------------------------------------------------------------------
// 水平伴随滤波（边界列）：单张系数图，按行、按 64 lane 块、按抽头累加
//   H_F(row, j) = Σ_t g[t] · F(row, j + t − left)，patch 已含 halo 列
// 索引链：Arange → Compares(GE 0 / LT cols) + And → Maxs/Mins 钳位 → Gather → Select 置零（零填充）
// 与 forward 的 HorizontalMomentsVf 使用同一索引链，区别仅是只处理单张系数图（而非 X/Y 的 5 个矩）
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void HorizontalFieldVf(__ubuf__ T* patch, __ubuf__ T* weights, __ubuf__ T* horizontal,
                                          uint16_t patchRows, uint16_t patchPitch, uint16_t outputPitch,
                                          uint16_t windowSize, int32_t left, int32_t cols)
{
    // 索引链保持 int32：3510 的 Reg::Arange 不支持 uint32 目标寄存器
    AscendC::Reg::RegTensor<int32_t> ix;
    AscendC::Reg::RegTensor<int32_t> clipped;
    AscendC::Reg::RegTensor<T> rx, rw, total, z;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg good, lower, upper;
    AscendC::Reg::Duplicate(z, static_cast<T>(0));
    for (uint16_t row = 0; row < patchRows; ++row) {
        for (uint16_t chunk = 0; chunk < outputPitch / kLaneF32; ++chunk) {
            AscendC::Reg::Duplicate(total, static_cast<T>(0));
            for (uint16_t tap = 0; tap < windowSize; ++tap) {
                AscendC::Reg::Arange(ix, static_cast<int32_t>(chunk) * kLaneF32 + static_cast<int32_t>(tap) - left);
                AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::GE>(lower, ix, static_cast<int32_t>(0), full);
                AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::LT>(upper, ix, cols, full);
                AscendC::Reg::And(good, lower, upper, full);
                // 先钳位地址保证不越界，再把越界 lane 置零（零填充语义）
                AscendC::Reg::Maxs(clipped, ix, static_cast<int32_t>(0), full);
                AscendC::Reg::Mins(clipped, clipped, cols - 1, full);
                // vgather2 b32→b32 要求 uint32 元素索引：钳位后 ∈ [0, cols-1]，int32 与 uint32 位模式一致
                AscendC::Reg::RegTensor<uint32_t>& uidx = *reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>*>(&clipped);
                AscendC::Reg::Gather(rx, patch + static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch), uidx,
                                     full);
                // Select(dst, src0, src1, mask)：掩码为真取 src0 ⇒ good 的 lane 保留采样值，其余 lane 取 0
                AscendC::Reg::Select(rx, rx, z, good);
                // 权重抽头广播到全部 lane（DIST_BRC_B32 搬运 1 个 b32 元素，源地址 4 B 对齐）
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(rw, weights + tap);
                AscendC::Reg::MulAddDst(total, rx, rw, full);      // total += F(ρ, j + t − left) · g[t]
            }
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) +
                                static_cast<int32_t>(chunk) * kLaneF32;
            AscendC::Reg::StoreAlign(horizontal + off, total, full);
        }
    }
}

// ---------------------------------------------------------------------------
// 水平伴随滤波（内部列）：宽度 tile 完整、不触及图像左右边界
//（left == 0 && loaded == TW + K − 1）时省去边界谓词，仅保留 Mins 钳位保护 padding 输出 lane
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void HorizontalFieldInteriorVf(__ubuf__ T* patch, __ubuf__ T* weights, __ubuf__ T* horizontal,
                                                  uint16_t patchRows, uint16_t patchPitch, uint16_t outputPitch,
                                                  uint16_t windowSize, int32_t cols)
{
    AscendC::Reg::RegTensor<int32_t> ix;
    AscendC::Reg::RegTensor<int32_t> clipped;
    AscendC::Reg::RegTensor<T> rx, rw, total;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    for (uint16_t row = 0; row < patchRows; ++row) {
        for (uint16_t chunk = 0; chunk < outputPitch / kLaneF32; ++chunk) {
            AscendC::Reg::Duplicate(total, static_cast<T>(0));
            for (uint16_t tap = 0; tap < windowSize; ++tap) {
                AscendC::Reg::Arange(ix, static_cast<int32_t>(chunk) * kLaneF32 + static_cast<int32_t>(tap));
                AscendC::Reg::Mins(clipped, ix, cols - 1, full);
                AscendC::Reg::RegTensor<uint32_t>& uidx = *reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>*>(&clipped);
                AscendC::Reg::Gather(rx, patch + static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch), uidx,
                                     full);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(rw, weights + tap);
                AscendC::Reg::MulAddDst(total, rx, rw, full);
            }
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) +
                                static_cast<int32_t>(chunk) * kLaneF32;
            AscendC::Reg::StoreAlign(horizontal + off, total, full);
        }
    }
}

// ---------------------------------------------------------------------------
// 水平伴随滤波（编译期 K 特化，索引在行循环外按 chunk 生成并复用）
//
// 每个抽头 t 只需要一个 int32 索引张量（边界版再加一个 good 掩码），它们只依赖
// (tap, chunk, left, cols)，与行无关，所以在 chunk 层生成一次、行循环内复用。
// VF 内不能定义数组，因此 K 个抽头用 ix0..ix14 具名寄存器表示；下面的模板函数
// 按 `K > TAP` 做 if constexpr 裁剪，未使用的抽头声明会被编译器消除。
// ---------------------------------------------------------------------------

// 初始化第 TAP 个抽头的内部列索引：ix = clamp(base + TAP, 0, cols - 1)
template <int K, int TAP>
__simd_callee__ inline void InitInteriorIndex(AscendC::Reg::RegTensor<int32_t>& ix, int32_t base, int32_t cols,
                                              AscendC::Reg::MaskReg full)
{
    if constexpr (K > TAP) {
        AscendC::Reg::Arange(ix, base + TAP);
        AscendC::Reg::Mins(ix, ix, cols - 1, full);
    }
}

// 累加第 TAP 个抽头（内部列）：gather 当前行的采样值并累加 total += F * g[TAP]
template <int K, int TAP, typename T>
__simd_callee__ inline void AccumulateInteriorTap(AscendC::Reg::RegTensor<int32_t>& ix, __ubuf__ T* row,
                                                   __ubuf__ T* weights, AscendC::Reg::RegTensor<T>& total,
                                                   AscendC::Reg::MaskReg full)
{
    if constexpr (K > TAP) {
        AscendC::Reg::RegTensor<T> rx, rw;
        auto& uidx = *reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>*>(&ix);
        AscendC::Reg::Gather(rx, row, uidx, full);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(rw, weights + TAP);
        AscendC::Reg::MulAddDst(total, rx, rw, full);
    }
}

// 初始化第 TAP 个抽头的边界列索引：ix = clamp(base + TAP, 0, cols - 1)，
// good = (0 <= base + TAP < cols)，越界抽头在累加时被 Select 置零
template <int K, int TAP>
__simd_callee__ inline void InitBoundaryIndex(AscendC::Reg::RegTensor<int32_t>& ix,
                                              AscendC::Reg::MaskReg& good, AscendC::Reg::MaskReg& tmpmask,
                                              int32_t base, int32_t cols, AscendC::Reg::MaskReg full)
{
    if constexpr (K > TAP) {
        AscendC::Reg::Arange(ix, base + TAP);
        AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::GE>(good, ix, static_cast<int32_t>(0), full);
        AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::LT>(tmpmask, ix, cols, full);
        AscendC::Reg::And(good, good, tmpmask, full);
        AscendC::Reg::Maxs(ix, ix, static_cast<int32_t>(0), full);
        AscendC::Reg::Mins(ix, ix, cols - 1, full);
    }
}

// 累加第 TAP 个抽头（边界列）：越界 lane 的 gather 结果先被 Select 置零
template <int K, int TAP, typename T>
__simd_callee__ inline void AccumulateBoundaryTap(AscendC::Reg::RegTensor<int32_t>& ix,
                                                  AscendC::Reg::MaskReg& good, __ubuf__ T* row,
                                                  __ubuf__ T* weights, AscendC::Reg::RegTensor<T>& z,
                                                  AscendC::Reg::RegTensor<T>& total, AscendC::Reg::MaskReg full)
{
    if constexpr (K > TAP) {
        AscendC::Reg::RegTensor<T> rx, rw;
        auto& uidx = *reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>*>(&ix);
        AscendC::Reg::Gather(rx, row, uidx, full);
        AscendC::Reg::Select(rx, rx, z, good);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(rw, weights + TAP);
        AscendC::Reg::MulAddDst(total, rx, rw, full);
    }
}

// 内部列：索引按 chunk 生成一次，行循环复用
template <int K, typename T>
__simd_vf__ inline void HorizontalFieldInteriorKVf(__ubuf__ T* patch, __ubuf__ T* weights, __ubuf__ T* horizontal,
                                                   uint16_t patchRows, uint16_t patchPitch, uint16_t outputPitch,
                                                   int32_t cols)
{
    AscendC::Reg::RegTensor<int32_t> ix0, ix1, ix2, ix3, ix4, ix5, ix6, ix7, ix8, ix9, ix10, ix11, ix12, ix13, ix14;
    AscendC::Reg::RegTensor<T> total;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    const uint16_t chunks = static_cast<uint16_t>(outputPitch / kLaneF32);
    for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
        const int32_t base = static_cast<int32_t>(chunk) * kLaneF32;
        InitInteriorIndex<K, 0>(ix0, base, cols, full);
        InitInteriorIndex<K, 1>(ix1, base, cols, full);
        InitInteriorIndex<K, 2>(ix2, base, cols, full);
        InitInteriorIndex<K, 3>(ix3, base, cols, full);
        InitInteriorIndex<K, 4>(ix4, base, cols, full);
        InitInteriorIndex<K, 5>(ix5, base, cols, full);
        InitInteriorIndex<K, 6>(ix6, base, cols, full);
        InitInteriorIndex<K, 7>(ix7, base, cols, full);
        InitInteriorIndex<K, 8>(ix8, base, cols, full);
        InitInteriorIndex<K, 9>(ix9, base, cols, full);
        InitInteriorIndex<K, 10>(ix10, base, cols, full);
        InitInteriorIndex<K, 11>(ix11, base, cols, full);
        InitInteriorIndex<K, 12>(ix12, base, cols, full);
        InitInteriorIndex<K, 13>(ix13, base, cols, full);
        InitInteriorIndex<K, 14>(ix14, base, cols, full);
        for (uint16_t row = 0; row < patchRows; ++row) {
            AscendC::Reg::Duplicate(total, static_cast<T>(0));
            __ubuf__ T* rowPtr = patch + static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch);
            AccumulateInteriorTap<K, 0>(ix0, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 1>(ix1, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 2>(ix2, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 3>(ix3, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 4>(ix4, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 5>(ix5, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 6>(ix6, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 7>(ix7, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 8>(ix8, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 9>(ix9, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 10>(ix10, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 11>(ix11, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 12>(ix12, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 13>(ix13, rowPtr, weights, total, full);
            AccumulateInteriorTap<K, 14>(ix14, rowPtr, weights, total, full);
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) + base;
            AscendC::Reg::StoreAlign(horizontal + off, total, full);
        }
    }
}

// 边界列：索引与 good 掩码按 chunk 生成一次，行循环复用。
// 掩码寄存器数量有限（实测同时存活 >5 个 good 掩码会溢出到栈，K≥7 时性能明显劣化），
// 因此把 K 个抽头按 5 个一组拆成多个连续 VF（GROUP = 0,1,2，由 kernel 侧按 K 依次启动）：
//   - 每个 VF 只在 chunk 层生成组内 5 个抽头的索引 / good 掩码，行循环复用；
//   - 组 0 直接写 ubH_ 部分和，后续组从 ubH_ 读回该行部分和再继续累加并写回；
//     连续 VF 在 arch35 上由硬件保序，跨 VF 的 UB 写后读可见（与水平 VF → epilogue VF 同一机制）；
//   - 组内按 TAP 递增顺序 MulAddDst，组间从 UB 读回的 float 部分和与逐抽头累加完全一致，
//     结果与不分组版本逐位相同。
template <int K, int GROUP, typename T>
__simd_vf__ inline void HorizontalFieldKVfGroup(__ubuf__ T* patch, __ubuf__ T* weights, __ubuf__ T* horizontal,
                                                uint16_t patchRows, uint16_t patchPitch, uint16_t outputPitch,
                                                int32_t left, int32_t cols)
{
    constexpr int BASE = GROUP * 5;
    AscendC::Reg::RegTensor<int32_t> ix0, ix1, ix2, ix3, ix4;
    AscendC::Reg::MaskReg good0, good1, good2, good3, good4;
    AscendC::Reg::RegTensor<T> z, total;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg tmpmask;
    AscendC::Reg::Duplicate(z, static_cast<T>(0));
    const uint16_t chunks = static_cast<uint16_t>(outputPitch / kLaneF32);
    for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
        const int32_t base = static_cast<int32_t>(chunk) * kLaneF32 - left;
        InitBoundaryIndex<K, BASE + 0>(ix0, good0, tmpmask, base, cols, full);
        InitBoundaryIndex<K, BASE + 1>(ix1, good1, tmpmask, base, cols, full);
        InitBoundaryIndex<K, BASE + 2>(ix2, good2, tmpmask, base, cols, full);
        InitBoundaryIndex<K, BASE + 3>(ix3, good3, tmpmask, base, cols, full);
        InitBoundaryIndex<K, BASE + 4>(ix4, good4, tmpmask, base, cols, full);
        for (uint16_t row = 0; row < patchRows; ++row) {
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) +
                                static_cast<int32_t>(chunk) * kLaneF32;
            if constexpr (GROUP == 0) {
                AscendC::Reg::Duplicate(total, static_cast<T>(0));
            } else {
                AscendC::Reg::LoadAlign(total, horizontal + off);
            }
            __ubuf__ T* rowPtr = patch + static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch);
            AccumulateBoundaryTap<K, BASE + 0>(ix0, good0, rowPtr, weights, z, total, full);
            AccumulateBoundaryTap<K, BASE + 1>(ix1, good1, rowPtr, weights, z, total, full);
            AccumulateBoundaryTap<K, BASE + 2>(ix2, good2, rowPtr, weights, z, total, full);
            AccumulateBoundaryTap<K, BASE + 3>(ix3, good3, rowPtr, weights, z, total, full);
            AccumulateBoundaryTap<K, BASE + 4>(ix4, good4, rowPtr, weights, z, total, full);
            AscendC::Reg::StoreAlign(horizontal + off, total, full);
        }
    }
}

// ---------------------------------------------------------------------------
// 标量广播（每 worker 一次）：scale = grad_score（1 / D_safe 已乘进前向保存的导数图）
// consts[16] = grad_score[0]（初始化阶段由 DataCopyPad 写入，32B 对齐的标量位置）；
// 标量以 DIST_BRC_B32 广播到 64 lane（源地址 4 B 对齐），结果整行写入 scale 行（64 lane 同值）
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void ScaleVf(__ubuf__ T* consts, __ubuf__ T* scaleRow)
{
    AscendC::Reg::RegTensor<T> scale;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(scale, consts + kUbCGradScoreSlot);
    AscendC::Reg::StoreAlign(scaleRow, scale, full);
}

// ---------------------------------------------------------------------------
// 链式合成 + 标量缩放 → 写 dx / dy 平面
//   输入：G(v_mu1) / G(v_mu2) / G(v_s12) / G(v_s11)（已由「原地垂直 + 水平」算好，4 平面 [4L, A]；每平面只用前 rows 行）
//     （v_mu1 = s 对 mu1=G(x) 的导数系数；v_mu2 = s 对 mu2=G(y)；v_s12 = s 对 s12=G(x·y)；
//       v_s11 = s 对 s11=G(x²)，与 s22=G(y²) 相同，实现含公共因子 2；四图均已乘 M / D_safe 归一化）
//   链式：dxu = G(v_mu1) + Y·G(v_s12) + X·G(v_s11)；dyu = G(v_mu2) + X·G(v_s12) + Y·G(v_s11)
//     （X / Y 在输入像素位置逐元素参与，无 halo）
//   缩放：dx = dxu · scale；dy = dyu · scale（scale 每 VF 一次经 DIST_BRC_B32 广播）
// 注意：保持「先乘后加、G(v_s12) 与 G(v_s11) 分别相乘」，不要合并为 FMA 或提取公因子
//       （x == y 时 y·G(v_s12) 与 x·G(v_s11) 需要精确抵消）
// G(v_mu1) / G(v_mu2) / G(v_s12) / G(v_s11)、dxu / dyu、t0 / t1 全部驻留寄存器，不写回 UB
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void BackwardEpilogueVf(__ubuf__ T* grads, __ubuf__ T* xRows, __ubuf__ T* yRows,
                                           __ubuf__ T* scaleAddr, __ubuf__ T* output, uint16_t rows,
                                           uint16_t tileH, uint16_t gradPlaneRows, uint16_t outputPitch)
{
    AscendC::Reg::RegTensor<T> gMu1, gMu2, gS12, gS11, rx, ry, dxu, dyu, t0, t1, scale;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(scale, scaleAddr);   // 每 VF 一次
    const int32_t plane = static_cast<int32_t>(gradPlaneRows) * static_cast<int32_t>(outputPitch);   // L·A：平面行距
    const int32_t oplane = static_cast<int32_t>(tileH) * static_cast<int32_t>(outputPitch);          // TH·A：dx / dy 平面行距
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t chunk = 0; chunk < outputPitch / kLaneF32; ++chunk) {
            const int32_t ioff = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) +
                                 static_cast<int32_t>(chunk) * kLaneF32;
            // G(v_mu1) / G(v_mu2) / G(v_s12) / G(v_s11)：垂直 + 水平伴随已完成，直接读取（地址均为 64 float 的倍数 ⇒ 32B 对齐）
            AscendC::Reg::LoadAlign(gMu1, grads + ioff);
            AscendC::Reg::LoadAlign(gMu2, grads + plane + ioff);
            AscendC::Reg::LoadAlign(gS12, grads + 2 * plane + ioff);
            AscendC::Reg::LoadAlign(gS11, grads + 3 * plane + ioff);
            // 链式合成（X / Y 在输入像素位置逐元素参与，无 halo）：注意先乘后加，G(v_s12) 与 G(v_s11) 分别相乘
            AscendC::Reg::LoadAlign(rx, xRows + ioff);
            AscendC::Reg::LoadAlign(ry, yRows + ioff);
            AscendC::Reg::Mul(t0, ry, gS12, full);                   // y · G(v_s12)
            AscendC::Reg::Mul(t1, rx, gS11, full);                   // x · G(v_s11)
            AscendC::Reg::Add(dxu, gMu1, t0, full);
            AscendC::Reg::Add(dxu, dxu, t1, full);                   // dxu = G(v_mu1) + y·G(v_s12) + x·G(v_s11)
            AscendC::Reg::Mul(t0, rx, gS12, full);                   // x · G(v_s12)
            AscendC::Reg::Mul(t1, ry, gS11, full);                   // y · G(v_s11)
            AscendC::Reg::Add(dyu, gMu2, t0, full);
            AscendC::Reg::Add(dyu, dyu, t1, full);                   // dyu = G(v_mu2) + x·G(v_s12) + y·G(v_s11)
            AscendC::Reg::Mul(dxu, dxu, scale, full);                // dx = dxu · scale
            AscendC::Reg::Mul(dyu, dyu, scale, full);                // dy = dyu · scale
            AscendC::Reg::StoreAlign(output + ioff, dxu, full);                                       // dx 平面 [0, TH·A)
            AscendC::Reg::StoreAlign(output + oplane + ioff, dyu, full);                             // dy 平面 [TH·A, 2·TH·A)
        }
    }
}

} // namespace FusedSsimBackwardVf

#endif // FUSED_SSIM_BACKWARD_VF_H_
