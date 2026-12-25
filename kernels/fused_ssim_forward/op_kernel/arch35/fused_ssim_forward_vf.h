/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// kernels/fused_ssim_forward/op_kernel/arch35/fused_ssim_forward_vf.h
//
// fused_ssim_forward 的全部 __simd_vf__ 向量函数，
// 按数据流分为：置零 → 水平滑窗 → mask 净化/累加 → 垂直滑窗 + SSIM/导数 → 归约：
//
//   序号  类别                      VF                                 说明
//   1     置零                      ZeroBufferVf                       整块置零
//   2     置零                      ZeroBufferMaskedVf                 ubW_ 补零区 [16..64) 掩码写
//   3     水平滑窗（边界列）        HorizontalMomentsVf                水平 5 矩（带边界判断）
//   4     水平滑窗（内部列）        HorizontalMomentsInteriorVf        水平 5 矩（内部列）
//   5     mask 净化 / 预扫累加      SanitizeMaskVf / AccumulateMaskVf  mask 净化 / D 预扫累加
//   6     垂直滑窗 + SSIM/导数      ForwardEpilogueVf<HAS_MASK, T>     SSIM / 导数 / mask 加权 / 1/D
//   7     lane 级归约               LaneAccumVf                        Σ(M·s) 的 lane 累加
//   8     D → 1/D 归约              InvDVf / UnmaskedInvNVf            D_safe = D>0 ? D : 1 → invD（D=0 → 0）
//   9     score 标量乘法            MulScalarVf                        score = Σ · invD
//
// VF 编程约束：for 从 0 起；≤ 4 层 for；循环变量 uint16_t；
// 禁止数组；禁止访问对象级成员变量（kernel 侧提取为形参）；禁止运行时 if/else（仅 if constexpr）；
// 由 kernel 侧经 asc_vf_call<Vf<...>> 启动。
//
// 精度：除法使用 Reg::Div 默认模板参数（INTRINSIC，≤ 1 ULP），实测满足精度容差。
// =============================================================================

#ifndef FUSED_SSIM_FORWARD_VF_H_
#define FUSED_SSIM_FORWARD_VF_H_

#include "kernel_operator.h"

namespace FusedSsimForwardVf {

// 除法统一使用 AscendC::Reg::Div 默认模板参数（INTRINSIC 单条 vdiv，≤ 1 ULP）：
// 板级实测典型量级场景均满足精度容差（最坏误差 / 容差比 2.4e-4，余量 ≈ 4200×），
// 且开销最低（1.48 cycles/chunk）。本算子除法操作数（A·B、P·Q ≥ C2、D_safe ≥ 1、N）
// 均为正常量级，不受本机默认 __ASC_FTZ__（subnormal 冲 0）影响。

constexpr float kFltMax = 3.4028234663852886e38f;   // mask 有效值上界（0 ≤ v ≤ FLT_MAX）
constexpr int32_t kLaneF32 = 64;                    // b32 RegTensor 的 lane 数 = 256 B / sizeof(float)
constexpr float kSsimC1 = 1.0e-4f;                  // SSIM 稳定常数 C1
constexpr float kSsimC2 = 9.0e-4f;                  // SSIM 稳定常数 C2

// ---------------------------------------------------------------------------
// 整块置零：把 UB 的 [0, blocks*64) float 置零（整 64 lane 块）
// 用于 X/Y patch 缺失的垂直 halo 行、ubP_ / ubMP_ partial 初始化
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
// 掩码置零：把 UB 的 [0, count) float 置零（count < 64，单块掩码写）
// 仅用于 ubW_[16..64)：掩码写不越过 ubW_ 的 64 float 边界
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void ZeroBufferMaskedVf(__ubuf__ T* dst, uint32_t count)
{
    AscendC::Reg::RegTensor<T> z;
    uint32_t remaining = count;
    // UpdateMask 按引用自动递减 remaining，禁止再手动减 64
    AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<T>(remaining);
    AscendC::Reg::Duplicate(z, static_cast<T>(0));
    AscendC::Reg::StoreAlign(dst, z, mask);
}

// ---------------------------------------------------------------------------
// 水平 5 矩滤波（边界列）：按行、按 64 lane 块、按抽头累加
//   H_F(row, j) = Σ_t g[t] · F(row, j + t − left)，patch 已含 halo 列
// 索引链：Arange → Compares(GE 0 / LT cols) + And → Maxs/Mins 钳位 → Gather → Select 置零（零填充）
// 平面顺序：X, Y, X², Y², X·Y；行 pitch：patch 为 patchPitch，输出为 outputPitch
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void HorizontalMomentsVf(__ubuf__ T* xPatch, __ubuf__ T* yPatch, __ubuf__ T* weights,
                                            __ubuf__ T* horizontal, uint16_t patchRows, uint16_t planeRows,
                                            uint16_t patchPitch, uint16_t outputPitch, uint16_t windowSize,
                                            int32_t left, int32_t cols, int32_t liveCols)
{
    // 索引链保持 int32：3510 的 Reg::Arange 不支持 uint32 目标寄存器
    AscendC::Reg::RegTensor<int32_t> ix;
    AscendC::Reg::RegTensor<int32_t> clipped;
    AscendC::Reg::RegTensor<T> rx, ry, rw, z, sx, sy, sxx, syy, sxy, t0, t1;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg good, lower, upper;
    AscendC::Reg::Duplicate(z, static_cast<T>(0));
    const uint16_t chunks = static_cast<uint16_t>((liveCols + kLaneF32 - 1) / kLaneF32);
    for (uint16_t row = 0; row < patchRows; ++row) {
        for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
            AscendC::Reg::Duplicate(sx, static_cast<T>(0));
            AscendC::Reg::Duplicate(sy, static_cast<T>(0));
            AscendC::Reg::Duplicate(sxx, static_cast<T>(0));
            AscendC::Reg::Duplicate(syy, static_cast<T>(0));
            AscendC::Reg::Duplicate(sxy, static_cast<T>(0));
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
                AscendC::Reg::Gather(rx, xPatch + static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch), uidx,
                                     full);
                AscendC::Reg::Gather(ry, yPatch + static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch), uidx,
                                     full);
                // Select(dst, src0, src1, mask)：掩码为真取 src0 ⇒ good 的 lane 保留采样值，其余 lane 取 0
                AscendC::Reg::Select(rx, rx, z, good);
                AscendC::Reg::Select(ry, ry, z, good);
                // 权重抽头广播到全部 lane（DIST_BRC_B32 搬运 1 个 b32 元素，源地址 4 B 对齐）
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(rw, weights + tap);
                AscendC::Reg::MulAddDst(sx, rx, rw, full);      // sx += X * g[t]
                AscendC::Reg::MulAddDst(sy, ry, rw, full);      // sy += Y * g[t]
                AscendC::Reg::Mul(t0, rx, rx, full);
                AscendC::Reg::MulAddDst(sxx, t0, rw, full);     // sxx += X² * g[t]
                AscendC::Reg::Mul(t1, ry, ry, full);
                AscendC::Reg::MulAddDst(syy, t1, rw, full);     // syy += Y² * g[t]
                AscendC::Reg::Mul(t0, rx, ry, full);
                AscendC::Reg::MulAddDst(sxy, t0, rw, full);     // sxy += X·Y * g[t]
            }
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) +
                                static_cast<int32_t>(chunk) * kLaneF32;
            const int32_t plane = static_cast<int32_t>(planeRows) * static_cast<int32_t>(outputPitch);
            AscendC::Reg::StoreAlign(horizontal + off, sx, full);
            AscendC::Reg::StoreAlign(horizontal + plane + off, sy, full);
            AscendC::Reg::StoreAlign(horizontal + 2 * plane + off, sxx, full);
            AscendC::Reg::StoreAlign(horizontal + 3 * plane + off, syy, full);
            AscendC::Reg::StoreAlign(horizontal + 4 * plane + off, sxy, full);
        }
    }
}

// ---------------------------------------------------------------------------
// 水平 5 矩滤波（内部列）：宽度 tile 完整、不触及图像左右边界
//（left == 0 && loaded == TW + K − 1）时省去边界谓词，仅保留 Mins 钳位保护 padding 输出 lane
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void HorizontalMomentsInteriorVf(__ubuf__ T* xPatch, __ubuf__ T* yPatch, __ubuf__ T* weights,
                                                     __ubuf__ T* horizontal, uint16_t patchRows, uint16_t planeRows,
                                                     uint16_t patchPitch, uint16_t outputPitch, uint16_t windowSize,
                                                     int32_t cols, int32_t liveCols)
{
    AscendC::Reg::RegTensor<int32_t> ix;
    AscendC::Reg::RegTensor<int32_t> clipped;
    AscendC::Reg::RegTensor<T> rx, ry, rw, sx, sy, sxx, syy, sxy, t0, t1;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    const uint16_t chunks = static_cast<uint16_t>((liveCols + kLaneF32 - 1) / kLaneF32);
    for (uint16_t row = 0; row < patchRows; ++row) {
        for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
            AscendC::Reg::Duplicate(sx, static_cast<T>(0));
            AscendC::Reg::Duplicate(sy, static_cast<T>(0));
            AscendC::Reg::Duplicate(sxx, static_cast<T>(0));
            AscendC::Reg::Duplicate(syy, static_cast<T>(0));
            AscendC::Reg::Duplicate(sxy, static_cast<T>(0));
            for (uint16_t tap = 0; tap < windowSize; ++tap) {
                AscendC::Reg::Arange(ix, static_cast<int32_t>(chunk) * kLaneF32 + static_cast<int32_t>(tap));
                AscendC::Reg::Mins(clipped, ix, cols - 1, full);
                AscendC::Reg::RegTensor<uint32_t>& uidx = *reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>*>(&clipped);
                AscendC::Reg::Gather(rx, xPatch + static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch), uidx,
                                     full);
                AscendC::Reg::Gather(ry, yPatch + static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch), uidx,
                                     full);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(rw, weights + tap);
                AscendC::Reg::MulAddDst(sx, rx, rw, full);
                AscendC::Reg::MulAddDst(sy, ry, rw, full);
                AscendC::Reg::Mul(t0, rx, rx, full);
                AscendC::Reg::MulAddDst(sxx, t0, rw, full);
                AscendC::Reg::Mul(t1, ry, ry, full);
                AscendC::Reg::MulAddDst(syy, t1, rw, full);
                AscendC::Reg::Mul(t0, rx, ry, full);
                AscendC::Reg::MulAddDst(sxy, t0, rw, full);
            }
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) +
                                static_cast<int32_t>(chunk) * kLaneF32;
            const int32_t plane = static_cast<int32_t>(planeRows) * static_cast<int32_t>(outputPitch);
            AscendC::Reg::StoreAlign(horizontal + off, sx, full);
            AscendC::Reg::StoreAlign(horizontal + plane + off, sy, full);
            AscendC::Reg::StoreAlign(horizontal + 2 * plane + off, sxx, full);
            AscendC::Reg::StoreAlign(horizontal + 3 * plane + off, syy, full);
            AscendC::Reg::StoreAlign(horizontal + 4 * plane + off, sxy, full);
        }
    }
}

// ---------------------------------------------------------------------------
// 水平 5 矩滤波（编译期 K 特化，索引在行循环外按 chunk 生成并复用）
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

// 累加第 TAP 个抽头（内部列）：gather x / y，计算 x^2、y^2、xy 并累加到 5 个窗口矩
template <int K, int TAP, typename T>
__simd_callee__ inline void AccumulateInteriorTap(
    AscendC::Reg::RegTensor<int32_t>& ix, __ubuf__ T* xRow, __ubuf__ T* yRow, __ubuf__ T* weights,
    AscendC::Reg::RegTensor<T>& sx, AscendC::Reg::RegTensor<T>& sy, AscendC::Reg::RegTensor<T>& sxx,
    AscendC::Reg::RegTensor<T>& syy, AscendC::Reg::RegTensor<T>& sxy, AscendC::Reg::MaskReg full)
{
    if constexpr (K > TAP) {
        AscendC::Reg::RegTensor<T> rx, ry, rw, t0, t1;
        auto& uidx = *reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>*>(&ix);
        AscendC::Reg::Gather(rx, xRow, uidx, full);
        AscendC::Reg::Gather(ry, yRow, uidx, full);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(rw, weights + TAP);
        AscendC::Reg::MulAddDst(sx, rx, rw, full);
        AscendC::Reg::MulAddDst(sy, ry, rw, full);
        AscendC::Reg::Mul(t0, rx, rx, full);
        AscendC::Reg::MulAddDst(sxx, t0, rw, full);
        AscendC::Reg::Mul(t1, ry, ry, full);
        AscendC::Reg::MulAddDst(syy, t1, rw, full);
        AscendC::Reg::Mul(t0, rx, ry, full);
        AscendC::Reg::MulAddDst(sxy, t0, rw, full);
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
__simd_callee__ inline void AccumulateBoundaryTap(
    AscendC::Reg::RegTensor<int32_t>& ix, AscendC::Reg::MaskReg& good, __ubuf__ T* xRow, __ubuf__ T* yRow,
    __ubuf__ T* weights, AscendC::Reg::RegTensor<T>& z, AscendC::Reg::RegTensor<T>& sx,
    AscendC::Reg::RegTensor<T>& sy, AscendC::Reg::RegTensor<T>& sxx, AscendC::Reg::RegTensor<T>& syy,
    AscendC::Reg::RegTensor<T>& sxy, AscendC::Reg::MaskReg full)
{
    if constexpr (K > TAP) {
        AscendC::Reg::RegTensor<T> rx, ry, rw, t0, t1;
        auto& uidx = *reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>*>(&ix);
        AscendC::Reg::Gather(rx, xRow, uidx, full);
        AscendC::Reg::Gather(ry, yRow, uidx, full);
        AscendC::Reg::Select(rx, rx, z, good);
        AscendC::Reg::Select(ry, ry, z, good);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(rw, weights + TAP);
        AscendC::Reg::MulAddDst(sx, rx, rw, full);
        AscendC::Reg::MulAddDst(sy, ry, rw, full);
        AscendC::Reg::Mul(t0, rx, rx, full);
        AscendC::Reg::MulAddDst(sxx, t0, rw, full);
        AscendC::Reg::Mul(t1, ry, ry, full);
        AscendC::Reg::MulAddDst(syy, t1, rw, full);
        AscendC::Reg::Mul(t0, rx, ry, full);
        AscendC::Reg::MulAddDst(sxy, t0, rw, full);
    }
}

// 内部列：索引按 chunk 生成一次，行循环复用
template <int K, typename T>
__simd_vf__ inline void HorizontalMomentsInteriorKVf(__ubuf__ T* xPatch, __ubuf__ T* yPatch, __ubuf__ T* weights,
                                                      __ubuf__ T* horizontal, uint16_t patchRows, uint16_t planeRows,
                                                      uint16_t patchPitch, uint16_t outputPitch, int32_t cols,
                                                      int32_t liveCols)
{
    AscendC::Reg::RegTensor<int32_t> ix0, ix1, ix2, ix3, ix4, ix5, ix6, ix7, ix8, ix9, ix10, ix11, ix12, ix13, ix14;
    AscendC::Reg::RegTensor<T> sx, sy, sxx, syy, sxy;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    const uint16_t chunks = static_cast<uint16_t>((liveCols + kLaneF32 - 1) / kLaneF32);
    const int32_t plane = static_cast<int32_t>(planeRows) * static_cast<int32_t>(outputPitch);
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
            AscendC::Reg::Duplicate(sx, static_cast<T>(0));
            AscendC::Reg::Duplicate(sy, static_cast<T>(0));
            AscendC::Reg::Duplicate(sxx, static_cast<T>(0));
            AscendC::Reg::Duplicate(syy, static_cast<T>(0));
            AscendC::Reg::Duplicate(sxy, static_cast<T>(0));
            const int32_t rowBase = static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch);
            __ubuf__ T* xRow = xPatch + rowBase;
            __ubuf__ T* yRow = yPatch + rowBase;
            AccumulateInteriorTap<K, 0>(ix0, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 1>(ix1, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 2>(ix2, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 3>(ix3, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 4>(ix4, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 5>(ix5, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 6>(ix6, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 7>(ix7, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 8>(ix8, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 9>(ix9, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 10>(ix10, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 11>(ix11, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 12>(ix12, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 13>(ix13, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            AccumulateInteriorTap<K, 14>(ix14, xRow, yRow, weights, sx, sy, sxx, syy, sxy, full);
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) + base;
            AscendC::Reg::StoreAlign(horizontal + off, sx, full);
            AscendC::Reg::StoreAlign(horizontal + plane + off, sy, full);
            AscendC::Reg::StoreAlign(horizontal + 2 * plane + off, sxx, full);
            AscendC::Reg::StoreAlign(horizontal + 3 * plane + off, syy, full);
            AscendC::Reg::StoreAlign(horizontal + 4 * plane + off, sxy, full);
        }
    }
}

// 边界列：索引与 good 掩码按 chunk 生成一次，行循环复用
template <int K, typename T>
__simd_vf__ inline void HorizontalMomentsKVf(__ubuf__ T* xPatch, __ubuf__ T* yPatch, __ubuf__ T* weights,
                                             __ubuf__ T* horizontal, uint16_t patchRows, uint16_t planeRows,
                                             uint16_t patchPitch, uint16_t outputPitch, int32_t left, int32_t cols,
                                             int32_t liveCols)
{
    AscendC::Reg::RegTensor<int32_t> ix0, ix1, ix2, ix3, ix4, ix5, ix6, ix7, ix8, ix9, ix10, ix11, ix12, ix13, ix14;
    AscendC::Reg::MaskReg good0, good1, good2, good3, good4, good5, good6, good7, good8, good9, good10, good11, good12, good13, good14;
    AscendC::Reg::RegTensor<T> z, sx, sy, sxx, syy, sxy;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg tmpmask;
    AscendC::Reg::Duplicate(z, static_cast<T>(0));
    const uint16_t chunks = static_cast<uint16_t>((liveCols + kLaneF32 - 1) / kLaneF32);
    const int32_t plane = static_cast<int32_t>(planeRows) * static_cast<int32_t>(outputPitch);
    for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
        const int32_t base = static_cast<int32_t>(chunk) * kLaneF32 - left;
        InitBoundaryIndex<K, 0>(ix0, good0, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 1>(ix1, good1, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 2>(ix2, good2, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 3>(ix3, good3, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 4>(ix4, good4, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 5>(ix5, good5, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 6>(ix6, good6, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 7>(ix7, good7, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 8>(ix8, good8, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 9>(ix9, good9, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 10>(ix10, good10, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 11>(ix11, good11, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 12>(ix12, good12, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 13>(ix13, good13, tmpmask, base, cols, full);
        InitBoundaryIndex<K, 14>(ix14, good14, tmpmask, base, cols, full);
        for (uint16_t row = 0; row < patchRows; ++row) {
            AscendC::Reg::Duplicate(sx, static_cast<T>(0));
            AscendC::Reg::Duplicate(sy, static_cast<T>(0));
            AscendC::Reg::Duplicate(sxx, static_cast<T>(0));
            AscendC::Reg::Duplicate(syy, static_cast<T>(0));
            AscendC::Reg::Duplicate(sxy, static_cast<T>(0));
            const int32_t rowBase = static_cast<int32_t>(row) * static_cast<int32_t>(patchPitch);
            __ubuf__ T* xRow = xPatch + rowBase;
            __ubuf__ T* yRow = yPatch + rowBase;
            AccumulateBoundaryTap<K, 0>(ix0, good0, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 1>(ix1, good1, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 2>(ix2, good2, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 3>(ix3, good3, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 4>(ix4, good4, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 5>(ix5, good5, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 6>(ix6, good6, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 7>(ix7, good7, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 8>(ix8, good8, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 9>(ix9, good9, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 10>(ix10, good10, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 11>(ix11, good11, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 12>(ix12, good12, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 13>(ix13, good13, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            AccumulateBoundaryTap<K, 14>(ix14, good14, xRow, yRow, weights, z, sx, sy, sxx, syy, sxy, full);
            const int32_t off = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) +
                                static_cast<int32_t>(chunk) * kLaneF32;
            AscendC::Reg::StoreAlign(horizontal + off, sx, full);
            AscendC::Reg::StoreAlign(horizontal + plane + off, sy, full);
            AscendC::Reg::StoreAlign(horizontal + 2 * plane + off, sxx, full);
            AscendC::Reg::StoreAlign(horizontal + 3 * plane + off, syy, full);
            AscendC::Reg::StoreAlign(horizontal + 4 * plane + off, sxy, full);
        }
    }
}

// ---------------------------------------------------------------------------
// mask 净化（主循环，仅 HAS_MASK 调用）
// 净化 ubM_（原地：无效值 → 0，尾部 lane j ≥ cols → 0），供 ForwardEpilogueVf 与 score 使用；
// 不统计 invalid_count，也不在主循环累加 D（D 由 D 预扫阶段完成）。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void SanitizeMaskVf(__ubuf__ T* maskUb, uint16_t rows, int32_t cols, uint16_t pitch)
{
    AscendC::Reg::RegTensor<T> value, zero;
    AscendC::Reg::RegTensor<int32_t> ids;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg good, finite, live;
    AscendC::Reg::Duplicate(zero, static_cast<T>(0));
    const uint16_t chunks = static_cast<uint16_t>((cols + kLaneF32 - 1) / kLaneF32);
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
            const int32_t off =
                static_cast<int32_t>(row) * static_cast<int32_t>(pitch) + static_cast<int32_t>(chunk) * kLaneF32;
            AscendC::Reg::LoadAlign(value, maskUb + off);
            // valid = (v >= 0) && (v <= FLT_MAX)：NaN 使两个比较都为假 ⇒ 自动判为无效
            AscendC::Reg::Compares<float, AscendC::CMPMODE::GE>(good, value, static_cast<T>(0), full);
            AscendC::Reg::Compares<float, AscendC::CMPMODE::LE>(finite, value, kFltMax, full);
            AscendC::Reg::And(good, good, finite, full);
            AscendC::Reg::Select(value, value, zero, good);
            // 尾部 lane 排除（j >= cols）
            AscendC::Reg::Arange(ids, static_cast<int32_t>(chunk) * kLaneF32);
            AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::LT>(live, ids, cols, full);
            AscendC::Reg::Select(value, value, zero, live);
            AscendC::Reg::StoreAlign(maskUb + off, value, full);
        }
    }
}

// ---------------------------------------------------------------------------
// mask 预扫累加（仅 HAS_MASK 调用）
// 净化 mask 并把有效值按广播后的每个输出位置累加到 64 lane partial（跨 tile 保持向量形态）；
// 尾部 lane（j ≥ cols）以 live 掩码排除；无效值（负数 / NaN / ±Inf）置 0。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void AccumulateMaskVf(__ubuf__ T* maskUb, __ubuf__ T* maskPartial, uint16_t rows, int32_t cols,
                                         uint16_t pitch)
{
    AscendC::Reg::RegTensor<T> value, mass, zero;
    AscendC::Reg::RegTensor<int32_t> ids;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg good, finite, live;
    AscendC::Reg::Duplicate(zero, static_cast<T>(0));
    AscendC::Reg::LoadAlign(mass, maskPartial);
    const uint16_t chunks = static_cast<uint16_t>((cols + kLaneF32 - 1) / kLaneF32);
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
            const int32_t off =
                static_cast<int32_t>(row) * static_cast<int32_t>(pitch) + static_cast<int32_t>(chunk) * kLaneF32;
            AscendC::Reg::LoadAlign(value, maskUb + off);
            AscendC::Reg::Compares<float, AscendC::CMPMODE::GE>(good, value, static_cast<T>(0), full);
            AscendC::Reg::Compares<float, AscendC::CMPMODE::LE>(finite, value, kFltMax, full);
            AscendC::Reg::And(good, good, finite, full);
            AscendC::Reg::Select(value, value, zero, good);
            AscendC::Reg::Arange(ids, static_cast<int32_t>(chunk) * kLaneF32);
            AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::LT>(live, ids, cols, full);
            AscendC::Reg::Select(value, value, zero, live);
            AscendC::Reg::Add(mass, mass, value, full);
        }
    }
    AscendC::Reg::StoreAlign(maskPartial, mass, full);
}

// ---------------------------------------------------------------------------
// 垂直滤波 + 逐像素 SSIM + 导数系数 + 加权 + 64 lane partial 累加
//   垂直：u/v/xx/yy/xy ← Σ_t g[t]·H_·(row + t − r)（水平面已含垂直 halo 行）
//   SSIM：A = 2uv + C1；B = 2(xy − uv) + C2；P = u² + v² + C1；Q = (xx − u²) + (yy − v²) + C2
//         s = A·B/(P·Q)；h = 2/(P·Q)（两次除法，方差与 score 均不做 clamp）
//   导数系数（四图含义：v_mu1 = s 对 mu1 的导数系数，mu1 = G(x)（x 的窗口均值）；
//   v_mu2 = s 对 mu2 的导数系数，mu2 = G(y)；v_s12 = s 对 s12 的导数系数，s12 = G(x·y)（互相关）；
//   v_s11 = s 对 s11 的导数系数，s11 = G(x²)；与 s22 = G(y²) 相同，实现含公共因子 2，
//   即 2·∂s/∂s11 = 2·∂s/∂s22）：
//   v_mu1 = h·(v·(B − A) − s·u·(Q − P))；v_mu2 = h·(u·(B − A) − s·v·(Q − P))；v_s12 = h·A；v_s11 = −h·s·P
//   HAS_MASK：s 的被加数乘以净化后的 M（无 mask 时 M 恒为 1，if constexpr 分支不编译）；
//   v_mu1/v_mu2/v_s12/v_s11 通过 h 的分子预乘 invD 一并乘上 invD（无 mask invD = 1/N；有 mask invD = D>0 ? 1/D : 0）
// 输出：ubO_ 4 平面（v_mu1, v_mu2, v_s12, v_s11，行 pitch outputPitch，平面行距 tileH）；ubP_ 的 64 lane partial
// ---------------------------------------------------------------------------
template <bool HAS_MASK, typename T>
__simd_vf__ inline void ForwardEpilogueVf(__ubuf__ T* horizontal, __ubuf__ T* weights, __ubuf__ T* maskUb,
                                          __ubuf__ T* output, __ubuf__ T* partial, __ubuf__ T* invDAddr,
                                          uint16_t rows, int32_t cols, uint16_t tileH, uint16_t patchRows,
                                          uint16_t outputPitch, uint16_t windowSize)
{
    AscendC::Reg::RegTensor<T> u, v, xx, yy, xy, t0, t1, t2, w, A, B, P, Q, s, h;
    AscendC::Reg::RegTensor<T> cMu1, cMu2, cS12, cS11, total, z, m, two, negOne, c1, c2, invD, twoInvD;
    AscendC::Reg::RegTensor<int32_t> ids;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg valid;
    AscendC::Reg::Duplicate(z, static_cast<T>(0));
    AscendC::Reg::Duplicate(two, static_cast<T>(2));
    AscendC::Reg::Duplicate(negOne, static_cast<T>(-1));
    AscendC::Reg::Duplicate(c1, kSsimC1);
    AscendC::Reg::Duplicate(c2, kSsimC2);
    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(invD, invDAddr);
    AscendC::Reg::Duplicate(twoInvD, static_cast<T>(2));
    AscendC::Reg::Mul(twoInvD, twoInvD, invD, full);   // h 的分子预乘 invD：v_mu1/v_mu2/v_s12/v_s11 自动含 1/D_safe（D_safe = D>0 ? D : 1）
    AscendC::Reg::LoadAlign(total, partial);
    const int32_t plane = static_cast<int32_t>(patchRows) * static_cast<int32_t>(outputPitch);
    const uint16_t chunks = static_cast<uint16_t>((cols + kLaneF32 - 1) / kLaneF32);
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
            const int32_t col = static_cast<int32_t>(chunk) * kLaneF32;
            AscendC::Reg::Duplicate(u, static_cast<T>(0));
            AscendC::Reg::Duplicate(v, static_cast<T>(0));
            AscendC::Reg::Duplicate(xx, static_cast<T>(0));
            AscendC::Reg::Duplicate(yy, static_cast<T>(0));
            AscendC::Reg::Duplicate(xy, static_cast<T>(0));
            // 垂直高斯：行 row+tap 索引含 halo 的水平面行；地址均为 64 float 的倍数 ⇒ LoadAlign 32B 对齐
            for (uint16_t tap = 0; tap < windowSize; ++tap) {
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(w, weights + tap);
                const int32_t hoff = static_cast<int32_t>(row + tap) * static_cast<int32_t>(outputPitch) + col;
                AscendC::Reg::LoadAlign(t0, horizontal + hoff);
                AscendC::Reg::MulAddDst(u, t0, w, full);
                AscendC::Reg::LoadAlign(t0, horizontal + plane + hoff);
                AscendC::Reg::MulAddDst(v, t0, w, full);
                AscendC::Reg::LoadAlign(t0, horizontal + 2 * plane + hoff);
                AscendC::Reg::MulAddDst(xx, t0, w, full);
                AscendC::Reg::LoadAlign(t0, horizontal + 3 * plane + hoff);
                AscendC::Reg::MulAddDst(yy, t0, w, full);
                AscendC::Reg::LoadAlign(t0, horizontal + 4 * plane + hoff);
                AscendC::Reg::MulAddDst(xy, t0, w, full);
            }
            // A = 2uv + C1
            AscendC::Reg::Mul(A, u, v, full);
            AscendC::Reg::Mul(A, A, two, full);
            AscendC::Reg::Add(A, A, c1, full);
            // B = 2(xy - uv) + C2
            AscendC::Reg::Mul(t0, u, v, full);
            AscendC::Reg::Sub(t0, xy, t0, full);
            AscendC::Reg::Mul(B, t0, two, full);
            AscendC::Reg::Add(B, B, c2, full);
            // P = u^2 + v^2 + C1
            AscendC::Reg::Mul(P, u, u, full);
            AscendC::Reg::Mul(t0, v, v, full);
            AscendC::Reg::Add(P, P, t0, full);
            AscendC::Reg::Add(P, P, c1, full);
            // Q = (xx - u^2) + (yy - v^2) + C2（方差不做 clamp_min）
            AscendC::Reg::Mul(t0, u, u, full);
            AscendC::Reg::Sub(Q, xx, t0, full);
            AscendC::Reg::Mul(t0, v, v, full);
            AscendC::Reg::Sub(t0, yy, t0, full);
            AscendC::Reg::Add(Q, Q, t0, full);
            AscendC::Reg::Add(Q, Q, c2, full);
            // s = A*B / (P*Q)；h = 2 / (P*Q)（Reg::Div INTRINSIC）
            AscendC::Reg::Mul(t0, P, Q, full);
            AscendC::Reg::Mul(s, A, B, full);
            AscendC::Reg::Div(s, s, t0, full);
            AscendC::Reg::Div(h, twoInvD, t0, full);  // h = (2·invD)/(P·Q)
            // v_mu1 = h*(v*(B-A) - s*u*(Q-P))；v_mu2 = h*(u*(B-A) - s*v*(Q-P))
            AscendC::Reg::Sub(t1, B, A, full);
            AscendC::Reg::Sub(t2, Q, P, full);
            AscendC::Reg::Mul(cMu1, v, t1, full);
            AscendC::Reg::Mul(t0, s, u, full);
            AscendC::Reg::Mul(t0, t0, t2, full);
            AscendC::Reg::Sub(cMu1, cMu1, t0, full);
            AscendC::Reg::Mul(cMu1, cMu1, h, full);
            AscendC::Reg::Mul(cMu2, u, t1, full);
            AscendC::Reg::Mul(t0, s, v, full);
            AscendC::Reg::Mul(t0, t0, t2, full);
            AscendC::Reg::Sub(cMu2, cMu2, t0, full);
            AscendC::Reg::Mul(cMu2, cMu2, h, full);
            // v_s12 = h*A；v_s11 = -(h*s*P)（含公共因子 2：2·∂s/∂s11 = 2·∂s/∂s22）
            AscendC::Reg::Mul(cS12, h, A, full);
            AscendC::Reg::Mul(cS11, h, s, full);
            AscendC::Reg::Mul(cS11, cS11, P, full);
            AscendC::Reg::Mul(cS11, cS11, negOne, full);
            if constexpr (HAS_MASK) {
                // 前向保存的导数图再乘 mask M；score 的被加数 = M ⊙ s（M 为 SanitizeMaskVf 净化后的值）
                // （invD 已折进 h；无 mask 时 M 恒为 1、无需额外乘法；D=0 时 invD=0 ⇒ h=0 ⇒ 导数图全 0）
                const int32_t moff = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) + col;
                AscendC::Reg::LoadAlign(m, maskUb + moff);
                AscendC::Reg::Mul(cMu1, cMu1, m, full);
                AscendC::Reg::Mul(cMu2, cMu2, m, full);
                AscendC::Reg::Mul(cS12, cS12, m, full);
                AscendC::Reg::Mul(cS11, cS11, m, full);
                AscendC::Reg::Mul(s, s, m, full);
            }
            // 4 个 TH 行平面：v_mu1, v_mu2, v_s12, v_s11（行 pitch A）
            const int32_t ooff = static_cast<int32_t>(row) * static_cast<int32_t>(outputPitch) + col;
            const int32_t oplane = static_cast<int32_t>(tileH) * static_cast<int32_t>(outputPitch);
            AscendC::Reg::StoreAlign(output + ooff, cMu1, full);
            AscendC::Reg::StoreAlign(output + oplane + ooff, cMu2, full);
            AscendC::Reg::StoreAlign(output + 2 * oplane + ooff, cS12, full);
            AscendC::Reg::StoreAlign(output + 3 * oplane + ooff, cS11, full);
            // 只有有效输出列 (j < cols) 进入 64 lane partial；partial 跨 tile 保持向量形态
            AscendC::Reg::Arange(ids, col);
            AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::LT>(valid, ids, cols, full);
            AscendC::Reg::Select(s, s, z, valid);
            AscendC::Reg::Add(total, total, s, full);
        }
    }
    AscendC::Reg::StoreAlign(partial, total, full);
}

// ---------------------------------------------------------------------------
// lane 级归约：dst[lane] = Σ_{v=0..workers-1} src[v*64 + lane]，按 worker 编号顺序累加
//（固定累加顺序以保证确定性）
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void LaneAccumVf(__ubuf__ T* src, __ubuf__ T* dst, uint16_t workers)
{
    AscendC::Reg::RegTensor<T> total, value;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate(total, static_cast<T>(0));
    for (uint16_t v = 0; v < workers; ++v) {
        AscendC::Reg::LoadAlign(value, src + static_cast<int32_t>(v) * kLaneF32);
        AscendC::Reg::Add(total, total, value, full);
    }
    AscendC::Reg::StoreAlign(dst, total, full);
}

// ---------------------------------------------------------------------------
// invD 计算（仅 HAS_MASK）：invD = 1 / (D > 0 ? D : 1)，D = 0（或无效）时 invD = 0
// 标量 D 以 DIST_BRC_B32 广播到 64 lane，结果写满 invD 行（64 lane 同值）
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void InvDVf(__ubuf__ T* dAddr, __ubuf__ T* invDAddr)
{
    AscendC::Reg::RegTensor<T> den, safe, one, inv, zero;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg positive;
    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(den, dAddr);
    AscendC::Reg::Duplicate(one, static_cast<T>(1));
    AscendC::Reg::Duplicate(zero, static_cast<T>(0));
    AscendC::Reg::Compares<float, AscendC::CMPMODE::GT>(positive, den, static_cast<T>(0), full);
    AscendC::Reg::Select(safe, den, one, positive);
    AscendC::Reg::Div(inv, one, safe, full);
    AscendC::Reg::Select(inv, inv, zero, positive);
    AscendC::Reg::StoreAlign(invDAddr, inv, full);
}

// ---------------------------------------------------------------------------
// 无 mask 时的 invN 计算：invN = 1 / N（N = B·C·H·W），写满 invD 行（64 lane 同值）
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void UnmaskedInvNVf(__ubuf__ T* invDAddr, T totalPixels)
{
    AscendC::Reg::RegTensor<T> inv, den;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate(inv, static_cast<T>(1));
    AscendC::Reg::Duplicate(den, totalPixels);
    AscendC::Reg::Div(inv, inv, den, full);
    AscendC::Reg::StoreAlign(invDAddr, inv, full);
}

// ---------------------------------------------------------------------------
// score 标量乘法：dst = num[0] · mul[0]（score = Σ · invD）
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void MulScalarVf(__ubuf__ T* numAddr, __ubuf__ T* mulAddr, __ubuf__ T* dstAddr)
{
    AscendC::Reg::RegTensor<T> num, mul;
    AscendC::Reg::MaskReg full = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(num, numAddr);
    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B32>(mul, mulAddr);
    AscendC::Reg::Mul(num, num, mul, full);
    AscendC::Reg::StoreAlign(dstAddr, num, full);
}

} // namespace FusedSsimForwardVf

#endif // FUSED_SSIM_FORWARD_VF_H_
