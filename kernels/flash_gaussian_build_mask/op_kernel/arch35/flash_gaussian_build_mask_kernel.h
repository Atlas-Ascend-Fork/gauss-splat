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
// flash_gaussian_build_mask_package/op_kernel/arch35/flash_gaussian_build_mask_kernel.h
// =============================================================================
//
// ROLE: normal 主模板（tilingKey=0）设备侧 kernel，FlashGaussianBuildMask on
//   arch35（Ascend 950 / A5，DAV_3510，AIV-only，regbase 纯 Vector）。
//   实现 docs/flash_gaussian_build_mask/design/Kernel.md §9 与
//   mask 语义：两级过滤（Y 预过滤 → bbox + 中心/椭圆联合精过滤）+ GatherMask
//   有序压缩，flat (b,c)×tile 任务空间。
//
// tile 行分桶架构（两阶段：多核协作按 tile 行分桶 + 逐 tile 融合过滤与输出）：
//   1. Phase A1（多核均分 batch，统计每核命中各 tile 行的高斯数）：
//      将所有 view 的高斯按 gaussNumPerLoop 切批后均匀分给各核；每核计算所辖高斯的
//      2D bbox（GetRect），统计每个 tile 行 r ∈ [0, Rq) 的命中数（按 8 向上取整），
//      流式写入 GM 的每核行计数表 coreRowCount[core][view, r]。
//   2. Phase A2（多核并行汇总前缀偏移）：
//      每个核负责若干 (view, r) 行，读取全部核在该行的计数并求前缀和，写出各核的
//      bucket 内写入起点 W 与 bucket 总长度 L 至 GM 的 bucketOffset[view, r]。因每批计数已按 8
//      （32B）对齐，不同核的写入区间天然按 32B 边界隔离，并发写 bucket 互不覆盖。
//   3. Phase A3（多核重扫并压缩写入行 bucket）：
//      按与 A1 相同的 batch 重扫并计算 bbox；对每个 tile 行 r 将命中的 11 路属性 + 1 路
//      原始索引（共 12 路）压缩写入对应行 bucket。同一核在各行的片段紧密排列，
//      仅在核与核之间按 8 对齐：片段末端不足 8 的位置填充 sentinel -1.0f（后续 bbox
//      粗过滤会自动剔除 sentinel）。按（核升序、批序）写入保证了 bucket 内高斯有序。
//   4. Phase B（逐 tile 过滤与输出）：
//      每个核处理分配到的 (view, tile) 任务：
//      - 常规行对齐 tile（ty == q * tileSize）：读取第 q 行 bucket，在 UB 内融合完成
//        bbox 粗过滤与中心/椭圆相交精过滤（BoundFilterFused），将最终命中的
//        gauss_index 和 tile_depths 追加写出，并累计 tile_sum。同一核处理的同行连续 tile
//        作为一段共享 bucket 读取（ProcessRowRun），每批只读入一次；
//      - 纵向越界 tile（ty + tileSize <= 0 或 ty >= imageHeight）：直接记 tile_sum = 0；
//      - 非对齐或 NaN ty：走 fallback 路径直接扫描原始 view 输入完成过滤（FallbackTileFilter）。
//   跨核同步：Phase A1 / A2 / A3 结束后各执行一次 SyncBarrier（MTE3 排空 + 清 cache + SyncAll）。
//   Phase B 前，各核按每行候选数 L 加权重划 tile 区间（RebalancePhaseBTasks），使各核负载均衡。
//
// 硬件适配要点：
//   - GM ↔ UB 搬运统一使用 1B 粒度的 DataCopyPad，并对输入/输出末端做边界裁剪，
//     避免非 32B 对齐地址或尾批 8 对齐补齐引起越界访问；
//   - predicate 计算与 GatherMask 有序压缩通过 asc_vf_call 调用 __simd_vf__ vector 函数完成；
//   - 输出 gauss_index / tile_depths 仅写出按 8 对齐的有效前缀，下游按 tile_sum 读取。
//
// UB 内存布局（O(1) 固定上界，与 view 数 B*C 及 tile 行数 Rq 无关）：
//   - 按批缩放的 29 路 fp32 lane：Input(11) + Mask(1) + Compute(11) + GatherIndex(1)
//     + Dst2(5，A3 第二压缩目标 / Phase B 行段缓冲)，
//     每路字节数 = gaussNumPerLoop * 4 B；
//   - 固定容量 buffer：TileSum(512×4B) + CountAcc 行窗 + BatchPrefix。
// =============================================================================

#pragma once

#include "kernel_operator.h"                         // Ascend C kernel framework (AscendC:: namespace)
#include "flash_gaussian_build_mask_tiling_struct.h" // FlashGaussianBuildMaskTilingData / GATHER_NUM_SLOTS
#include "kernel_operator_cache_intf.h"              // DataCacheCleanAndInvalid (跨核可见性)

using namespace AscendC;

// ---------------------------------------------------------------------------
// 常量（INPUT_BUFFER_NUM / COMPUTE_BUFFER_NUM / TILE_SUM_BUF_ELEMS /
// COUNT_ACC_ROW_CAP 统一定义于 flash_gaussian_build_mask_tiling_struct.h，
// 与 Host Tiling 保持单一真源）
// ---------------------------------------------------------------------------
constexpr uint32_t CORE_ROW_COUNT_CHUNK_ELEMS = 8192; // 每核行计数表清零单块上限（32 KB ≤ uint16 65535 B）

// InputTensor 11 路 lane 下标（前 7 路为数据属性，后 4 路为 2D bbox）：
//   - IL_OP     初始存放 opacity，经 GetRect 覆写为 w2 = 2 * bbox_mult * ln(256 * opacity)
//   - IL_C00/01 初始存放 covars2d 对角元 cov00/cov11 供 GetRect 使用，
//               随后在 CopyInViewPhase2 中覆写为 conics c00/c01
constexpr uint32_t IL_MX = 0;      // means2d x
constexpr uint32_t IL_MY = 1;      // means2d y
constexpr uint32_t IL_OP = 2;      // opacity → GetRect 后存 w2
constexpr uint32_t IL_C00 = 3;     // cov00 → w → CopyInViewPhase2 后存 conics c00
constexpr uint32_t IL_C01 = 4;     // cov11 → h → CopyInViewPhase2 后存 conics c01
constexpr uint32_t IL_C11 = 5;     // conics c11
constexpr uint32_t IL_DEPTHS = 6;  // depths
constexpr uint32_t IL_RMIN_W = 7;  // bbox 左边界 rmin_w（GetRect 产出）
constexpr uint32_t IL_RMIN_H = 8;  // bbox 上边界 rmin_h
constexpr uint32_t IL_RMAX_W = 9;  // bbox 右边界 rmax_w
constexpr uint32_t IL_RMAX_H = 10; // bbox 下边界 rmax_h

// 计算/压缩 lane 下标（GL_M0..GL_DEPTH 与压缩波 dst 连续；L1 尾批 GetRect 暂存复用前 5 路）
constexpr uint32_t GL_M0 = 0;
constexpr uint32_t GL_M1 = 1;
constexpr uint32_t GL_OP = 2;
constexpr uint32_t GL_C00 = 3;
constexpr uint32_t GL_C01 = 4;
constexpr uint32_t GL_C11 = 5;
constexpr uint32_t GL_DEPTH = 6;
constexpr uint64_t REBALANCE_MIN_WORK = 4000000ULL; // N·Rq 低于此值不做加权均衡（开销 > 收益）

// GM User Workspace tile 行 bucket 12 路 slot 下标（布局 [totalBucketRows, 12, laneStride]）：
// 前 11 路与 InputTensor/ComputingTensor 顺序一致，第 12 路存原始高斯索引 gidx
constexpr uint32_t SLOT_MX = 0;
constexpr uint32_t SLOT_MY = 1;
constexpr uint32_t SLOT_OP = 2;
constexpr uint32_t SLOT_C00 = 3;
constexpr uint32_t SLOT_C01 = 4;
constexpr uint32_t SLOT_C11 = 5;
constexpr uint32_t SLOT_DEPTHS = 6;
constexpr uint32_t SLOT_RMIN_W = 7;
constexpr uint32_t SLOT_RMIN_H = 8;
constexpr uint32_t SLOT_RMAX_W = 9;
constexpr uint32_t SLOT_RMAX_H = 10;
constexpr uint32_t SLOT_GIDX = 11;

constexpr int32_t FLOAT_SIZE = 4; // fp32 字节

constexpr float ZERO_FLOAT_VALUE = 0.0f;
constexpr float ONE_FLOAT_VALUE = 1.0f;
constexpr float TWO_FLOAT_VALUE = 2.0f;
constexpr float LN2 = 0.69314718055f; // 与 golden / ST oracle 同一常量（Validation.md 步骤 1）
constexpr float LN2_COEFF = 8.0f;     // power = ln2·(8 + log2(op))

#define Ceil8(num) (static_cast<uint32_t>(((num) + 7) & ~uint64_t(7)))

// 分桶 slot 与对齐常量（GATHER_NUM_SLOTS / BUCKET_ALIGN_ELEMS）统一定义于
// flash_gaussian_build_mask_tiling_struct.h，其余核数相关 stride
// （lanePad / bucketOffsetRowStride / bucketTotalLenIdx）按实际启用核数
// td_->blockDim 在 Host Tiling 与 Kernel 侧以同一公式动态推导。

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskRadiusHeadVF — S1→S2 头段 VF 链（API.md §1 VF 链 1）
//
//   链长: Log2 → Muls → Adds → Muls → Mul → Sqrt = 6 ≤ 7；非 Cast；
//   x/y 轴两次独立 asc_vf_call（cov00Src / cov11Src 对称换参）。
//   输出: w2 = 2·(LN2·log2(op) + 8·LN2) 折叠 lane（跨段存活，S6/S7 椭圆 c 项消费）与
//         √(cov·w2) lane；⌊·⌋+1 尾步（Floor 无 VF-safe 形，API.md §1 断点注记）在
//         VF 外以整张量 API 收尾。
//   UpdateMask 引用传递：count 内部自动递减 VL_T（float:64），调用后不可手动递减。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void
FlashGaussianBuildMaskRadiusHeadVF(__ubuf__ T *w2Dst,  // 输出: 2·power 折叠 lane
                                   __ubuf__ T *sqDst,  // 输出: √(cov·w2) lane
                                   __ubuf__ T *opSrc,  // 输入: opacity lane
                                   __ubuf__ T *covSrc, // 输入: covars2d 对角元 lane（x 轴 cov00 / y 轴 cov11）
                                   T bbox_mult2, // 输入：2·bbox_mult (FastGS紧凑盒乘数； 1.0-> 2.0 = 原行为)
                                   uint32_t count,       // 元素数 = curGaussNum（8 对齐 lane 长）
                                   uint16_t repeatTimes) // 寄存器迭代数 = CeilDiv(count, VL_T)
{
    constexpr uint32_t repeatElm = GetVecLen() / sizeof(T);
    AscendC::Reg::RegTensor<T> vOp, vCov, vT, vW2, vSq;
    AscendC::Reg::MaskReg mask;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(vOp, opSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vCov, covSrc + i * repeatElm);
        AscendC::Reg::Log2(vT, vOp, mask);                 // 1. log2(op)
        AscendC::Reg::Muls(vT, vT, LN2, mask);             // 2. LN2·log2(op)
        AscendC::Reg::Adds(vT, vT, LN2 * LN2_COEFF, mask); // 3. + 8·LN2 → power
        AscendC::Reg::Muls(vW2, vT, bbox_mult2, mask); // 4. ×（2·bbox_mult） → w2（折叠; bbox_mult=1 原行为）
        AscendC::Reg::Mul(vT, vCov, vW2, mask);        // 5. cov·w2
        AscendC::Reg::Sqrt(vSq, vT, mask);             // 6. √(cov·w2)
        AscendC::Reg::StoreAlign(w2Dst + i * repeatElm, vW2, mask);
        AscendC::Reg::StoreAlign(sqDst + i * repeatElm, vSq, mask);
    }
}

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskArangeVF — 原始索引 vector 生成（CreateVecIndex 等价 VF 落地）
//   调用阶段：Phase A3（步骤 2：生成本批原始高斯索引供行 bucket 压缩）与
//             Phase B fallback 路径（FallbackTileFilter 步骤 2：生成原始高斯索引供粗过滤压缩），
//             由 GaussIndexStage0 调用。
//   dst[i] = firstValue + i（fp32 整数编码，N ≤ 2^24−1 精确无损）。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void FlashGaussianBuildMaskArangeVF(__ubuf__ T *dst, int32_t firstValue, uint32_t count,
                                                       uint16_t repeatTimes)
{
    constexpr uint32_t repeatElm = GetVecLen() / sizeof(T);
    AscendC::Reg::RegTensor<T> vreg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::Arange(vreg, static_cast<T>(firstValue));
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::StoreAlign(dst + i * repeatElm, vreg, mask);
        AscendC::Reg::Adds(vreg, vreg, static_cast<T>(repeatElm), mask);
    }
}

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskYFilterMaskVF — 第一级 Y 预过滤 predicate（§5.3 FilterByGridY）
//   调用阶段：Phase A3（步骤 2：逐 tile 行生成 Y 区间重叠 0/1 mask，供后续原始索引与
//             11 路属性压缩入 bucket 使用）。
//   mask = (rmin_h < maxTy) ∧ (rmax_h > minTy)（开区间，相切不保留）→ 0/1 fp32 mask
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void FlashGaussianBuildMaskYFilterMaskVF(__ubuf__ T *maskDst, __ubuf__ T *rminHSrc,
                                                            __ubuf__ T *rmaxHSrc, T minTy, T maxTy, uint32_t count,
                                                            uint16_t repeatTimes)
{
    constexpr uint32_t repeatElm = GetVecLen() / sizeof(T);
    AscendC::Reg::RegTensor<T> vRminH, vRmaxH, vOut, vOnes, vZeros;
    AscendC::Reg::MaskReg preg, cmpLo, cmpHi, pred;
    AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(vOnes, ONE_FLOAT_VALUE, pregAll);
    AscendC::Reg::Duplicate(vZeros, ZERO_FLOAT_VALUE, pregAll);
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        preg = AscendC::Reg::UpdateMask<T>(sreg);
        AscendC::Reg::LoadAlign(vRminH, rminHSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vRmaxH, rmaxHSrc + i * repeatElm);
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(cmpLo, vRminH, maxTy, preg); // rmin_h < maxTy
        AscendC::Reg::CompareScalar<T, CMPMODE::GT>(cmpHi, vRmaxH, minTy, preg); // rmax_h > minTy
        AscendC::Reg::MaskAnd(pred, cmpLo, cmpHi, preg);
        AscendC::Reg::Select<T>(vOut, vOnes, vZeros, pred);
        AscendC::Reg::StoreAlign(maskDst + i * repeatElm, vOut, preg);
    }
}

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskBoundMaskVF — 第二级包围盒粗过滤谓词（§5.3 S4 ← 公式 2)）
//   all_in = (min(rmax_w, tx+ts) > max(rmin_w, tx)) ∧ (min(rmax_h, ty+ts) > max(rmin_h, ty))
//   → 0/1 fp32 物化
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void
FlashGaussianBuildMaskBoundMaskVF(__ubuf__ T *maskDst, __ubuf__ T *rminWSrc, __ubuf__ T *rminHSrc, __ubuf__ T *rmaxWSrc,
                                  __ubuf__ T *rmaxHSrc, T tx, T ty, T ts, uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t repeatElm = GetVecLen() / sizeof(T);
    AscendC::Reg::RegTensor<T> vRminW, vRminH, vRmaxW, vRmaxH;
    AscendC::Reg::RegTensor<T> vS0, vS1, vS2, vS3, vOut, vOnes, vZeros, vTx, vTy, vTxTs, vTyTs;
    AscendC::Reg::MaskReg preg, cGt, cLt, selW, selH, cmpX, cmpY, allIn;
    AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(vOnes, ONE_FLOAT_VALUE, pregAll);
    AscendC::Reg::Duplicate(vZeros, ZERO_FLOAT_VALUE, pregAll);
    AscendC::Reg::Duplicate(vTx, tx, pregAll);
    AscendC::Reg::Duplicate(vTy, ty, pregAll);
    AscendC::Reg::Duplicate(vTxTs, tx + ts, pregAll);
    AscendC::Reg::Duplicate(vTyTs, ty + ts, pregAll);
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        preg = AscendC::Reg::UpdateMask<T>(sreg);
        AscendC::Reg::LoadAlign(vRminW, rminWSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vRminH, rminHSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vRmaxW, rmaxWSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vRmaxH, rmaxHSrc + i * repeatElm);
        // s0 = max(rmin_w, tx)；s1 = min(rmax_w, tx+ts)；s2/s3 y 轴同构
        AscendC::Reg::CompareScalar<T, CMPMODE::GT>(cGt, vRminW, tx, preg);
        AscendC::Reg::Select<T>(vS0, vRminW, vTx, cGt);
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(cLt, vRmaxW, tx + ts, preg);
        AscendC::Reg::Select<T>(vS1, vRmaxW, vTxTs, cLt);
        AscendC::Reg::CompareScalar<T, CMPMODE::GT>(cGt, vRminH, ty, preg);
        AscendC::Reg::Select<T>(vS2, vRminH, vTy, cGt);
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(cLt, vRmaxH, ty + ts, preg);
        AscendC::Reg::Select<T>(vS3, vRmaxH, vTyTs, cLt);
        // all_in = (s1 > s0) ∧ (s3 > s2)（两轴开区间重叠）
        AscendC::Reg::Compare<T, CMPMODE::GT>(cmpX, vS1, vS0, preg);
        AscendC::Reg::Compare<T, CMPMODE::GT>(cmpY, vS3, vS2, preg);
        AscendC::Reg::MaskAnd(allIn, cmpX, cmpY, preg);
        AscendC::Reg::Select<T>(vOut, vOnes, vZeros, allIn);
        AscendC::Reg::StoreAlign(maskDst + i * repeatElm, vOut, preg);
    }
}

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskFineMaskVF — 第三级精过滤 predicate（§5.3 S5–S8 ← 公式 3)/4)）
//   调用阶段：Phase B 常规路径（BoundFilterFused 步骤 3）与 Phase B fallback 路径
//             （FallbackTileFilter 步骤 3）—— 在粗过滤压缩后的候选高斯上执行中心包含
//             与椭圆边相交精过滤，生成最终 0/1 mask。
//   center = (tx ≤ mx ≤ tx+ts−1) ∧ (ty ≤ my ≤ ty+ts−1)（闭区间，「A5 边界校正」GE）
//   isect  = flagX ∨ flagY（椭圆判别式 Δ/t₁/t₂ 符号判定，x 竖边 a=c11 / y 横边 a=c00）
//   mask   = center ∨ isect（all_in 已在融合前置粗过滤结构性施加）→ 0/1 fp32 mask
//   FP 结合序与 golden 逐位对齐（Δ = b²−(4·c11)·c、t₁/t₂ scalar 先乘——见行内注记）。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void FlashGaussianBuildMaskFineMaskVF(__ubuf__ T *maskDst, __ubuf__ T *mxSrc, __ubuf__ T *mySrc,
                                                         __ubuf__ T *w2Src, __ubuf__ T *c00Src, __ubuf__ T *c01Src,
                                                         __ubuf__ T *c11Src, T tx, T ty, T ts, uint32_t count,
                                                         uint16_t repeatTimes)
{
    constexpr uint32_t repeatElm = GetVecLen() / sizeof(T);
    AscendC::Reg::RegTensor<T> vMx, vMy, vW2, vC00, vC01, vC11;
    AscendC::Reg::RegTensor<T> vDx, vNear, vFar, vB, vC, vDelta, vT1, vT2, vSq, vOut, vOnes, vZeros, vTmp;
    AscendC::Reg::MaskReg preg, cgeTx, cleTxHi, cgeTy, cleTyHi, center;
    AscendC::Reg::MaskReg farX, cDelta, cT1Le, cT1Sq, cT2Ge, cT2Sq, orT1, orT2, flagX;
    AscendC::Reg::MaskReg farY, flagY, isect, finalM;
    AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(vOnes, ONE_FLOAT_VALUE, pregAll);
    AscendC::Reg::Duplicate(vZeros, ZERO_FLOAT_VALUE, pregAll);
    const T txHi = tx + ts - ONE_FLOAT_VALUE;
    const T tyHi = ty + ts - ONE_FLOAT_VALUE;
    // 远边选择阈值：golden「mxc·2 < tx + (tx + tile_size − 1.0)」——括号内先加后减，
    // 外层再加 tx；等价半阈值 0.5·s（÷2 精确，2·mx 溢出拐角与 golden 同型）。
    const T halfSpanX = float(0.5f) * (tx + (tx + ts - ONE_FLOAT_VALUE));
    const T halfSpanY = float(0.5f) * (ty + (ty + ts - ONE_FLOAT_VALUE));
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        preg = AscendC::Reg::UpdateMask<T>(sreg);
        AscendC::Reg::LoadAlign(vMx, mxSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vMy, mySrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vW2, w2Src + i * repeatElm);
        AscendC::Reg::LoadAlign(vC00, c00Src + i * repeatElm);
        AscendC::Reg::LoadAlign(vC01, c01Src + i * repeatElm);
        AscendC::Reg::LoadAlign(vC11, c11Src + i * repeatElm);

        // ── S5 中心包含（闭区间，A5 边界校正：下界 GE）──
        AscendC::Reg::CompareScalar<T, CMPMODE::GE>(cgeTx, vMx, tx, preg);
        AscendC::Reg::CompareScalar<T, CMPMODE::LE>(cleTxHi, vMx, txHi, preg);
        AscendC::Reg::CompareScalar<T, CMPMODE::GE>(cgeTy, vMy, ty, preg);
        AscendC::Reg::CompareScalar<T, CMPMODE::LE>(cleTyHi, vMy, tyHi, preg);
        AscendC::Reg::MaskAnd(center, cgeTx, cleTxHi, preg);
        AscendC::Reg::MaskAnd(cgeTy, cgeTy, cleTyHi, preg); // 复用 cgeTy 作 y 轴合成
        AscendC::Reg::MaskAnd(center, center, cgeTy, preg);

        // ── S6 x 方向竖边（a = c11）──
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(farX, vMx, halfSpanX, preg); // 2·mx < 2·tx+ts−1
        AscendC::Reg::Adds(vNear, vMx, float(-1.0f) * tx, preg);                 // mx − tx
        AscendC::Reg::Adds(vFar, vMx, float(-1.0f) * txHi, preg);                // mx − (tx+ts−1)
        AscendC::Reg::Select<T>(vDx, vNear, vFar, farX);                         // 取远离中心的竖边
        AscendC::Reg::Muls(vB, vC01, TWO_FLOAT_VALUE * float(-1.0f), preg);
        AscendC::Reg::Mul(vB, vB, vDx, preg); // b = −2·c01·dx
        AscendC::Reg::Mul(vC, vC00, vDx, preg);
        AscendC::Reg::Mul(vC, vC, vDx, preg);
        AscendC::Reg::Sub(vC, vC, vW2, preg);    // c = c00·dx² − w2
        AscendC::Reg::Mul(vDelta, vB, vB, preg); // b²
        // Δ = b² − (4·c11)·c —— 标量因子先乘（golden「4.0*c11」结合序）：c11 > FLT_MAX/4
        // 时 4·c11 → ±inf、(4·c11)·c → ∓inf、Δ = ±inf/NaN；后乘结合 (c11·c)·4 全程有限，
        // 极值 conics（±FLT_MAX 级）下 t²≤Δ 谓词翻转 → 必须与 golden 结合序逐位对齐
        // （×2/×4 为 2 的幂，无溢出时两种结合逐位一致，常规数据行为不变）。
        AscendC::Reg::Muls(vSq, vC11, TWO_FLOAT_VALUE * TWO_FLOAT_VALUE, preg); // 4·c11
        AscendC::Reg::Mul(vSq, vSq, vC, preg);                                  // (4·c11)·c
        AscendC::Reg::Sub(vDelta, vDelta, vSq, preg);                           // Δ = b² − (4·c11)·c
        // t1 = (ty−my)·(2·c11) + b、t2 = (ty+ts−1−my)·(2·c11) + b —— 同款结合序
        // （2·c11 先乘，c11 > FLT_MAX/2 → ±inf）；b − (my−ty′)·(2·c11) 与
        // (ty′−my)·(2·c11) + b 逐位一致（fl(a−b) = −fl(b−a)、b−(−x) = b+x 精确）。
        AscendC::Reg::Muls(vT1, vC11, TWO_FLOAT_VALUE, preg);      // 2·c11
        AscendC::Reg::Adds(vNear, vMy, float(-1.0f) * ty, preg);   // my − ty（vNear 已消费）
        AscendC::Reg::Mul(vT1, vNear, vT1, preg);                  // (my−ty)·(2·c11)
        AscendC::Reg::Sub(vT1, vB, vT1, preg);                     // t1
        AscendC::Reg::Muls(vT2, vC11, TWO_FLOAT_VALUE, preg);      // 2·c11
        AscendC::Reg::Adds(vNear, vMy, float(-1.0f) * tyHi, preg); // my − tyHi
        AscendC::Reg::Mul(vT2, vNear, vT2, preg);                  // (my−tyHi)·(2·c11)
        AscendC::Reg::Sub(vT2, vB, vT2, preg);                     // t2
        AscendC::Reg::CompareScalar<T, CMPMODE::GE>(cDelta, vDelta, ZERO_FLOAT_VALUE, preg); // Δ ≥ 0
        AscendC::Reg::CompareScalar<T, CMPMODE::LE>(cT1Le, vT1, ZERO_FLOAT_VALUE, preg);     // t1 ≤ 0
        AscendC::Reg::Mul(vSq, vT1, vT1, preg);
        AscendC::Reg::Compare<T, CMPMODE::LE>(cT1Sq, vSq, vDelta, preg); // t1² ≤ Δ
        AscendC::Reg::MaskOr(orT1, cT1Le, cT1Sq, preg);
        AscendC::Reg::CompareScalar<T, CMPMODE::GE>(cT2Ge, vT2, ZERO_FLOAT_VALUE, preg); // t2 ≥ 0
        AscendC::Reg::Mul(vSq, vT2, vT2, preg);
        AscendC::Reg::Compare<T, CMPMODE::LE>(cT2Sq, vSq, vDelta, preg); // t2² ≤ Δ
        AscendC::Reg::MaskOr(orT2, cT2Ge, cT2Sq, preg);
        AscendC::Reg::MaskAnd(flagX, cDelta, orT1, preg);
        AscendC::Reg::MaskAnd(flagX, flagX, orT2, preg);

        // ── S7 y 方向横边（a = c00，dy 取远横边，c = c11·dy² − w2，t1/t2 用 x 边界）──
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(farY, vMy, halfSpanY, preg);
        AscendC::Reg::Adds(vNear, vMy, float(-1.0f) * ty, preg);
        AscendC::Reg::Adds(vFar, vMy, float(-1.0f) * tyHi, preg);
        AscendC::Reg::Select<T>(vDx, vNear, vFar, farY); // dy（复用 vDx）
        AscendC::Reg::Muls(vB, vC01, TWO_FLOAT_VALUE * float(-1.0f), preg);
        AscendC::Reg::Mul(vB, vB, vDx, preg); // b = −2·c01·dy
        AscendC::Reg::Mul(vC, vC11, vDx, preg);
        AscendC::Reg::Mul(vC, vC, vDx, preg);
        AscendC::Reg::Sub(vC, vC, vW2, preg);                                   // c = c11·dy² − w2
        AscendC::Reg::Mul(vDelta, vB, vB, preg);                                // b²
        AscendC::Reg::Muls(vSq, vC00, TWO_FLOAT_VALUE * TWO_FLOAT_VALUE, preg); // 4·c00（先乘标量，同 S6）
        AscendC::Reg::Mul(vSq, vSq, vC, preg);                                  // (4·c00)·c
        AscendC::Reg::Sub(vDelta, vDelta, vSq, preg);                           // Δ = b² − (4·c00)·c
        AscendC::Reg::Muls(vT1, vC00, TWO_FLOAT_VALUE, preg);                   // 2·c00（先乘标量，同 S6）
        AscendC::Reg::Adds(vNear, vMx, float(-1.0f) * tx, preg);                // mx − tx（vNear 已消费）
        AscendC::Reg::Mul(vT1, vNear, vT1, preg);                               // (mx−tx)·(2·c00)
        AscendC::Reg::Sub(vT1, vB, vT1, preg);                                  // t1 = (tx−mx)·(2·c00) + b
        AscendC::Reg::Muls(vT2, vC00, TWO_FLOAT_VALUE, preg);                   // 2·c00
        AscendC::Reg::Adds(vNear, vMx, float(-1.0f) * txHi, preg);              // mx − txHi
        AscendC::Reg::Mul(vT2, vNear, vT2, preg);                               // (mx−txHi)·(2·c00)
        AscendC::Reg::Sub(vT2, vB, vT2, preg);                                  // t2 = (tx+ts−1−mx)·(2·c00) + b
        AscendC::Reg::CompareScalar<T, CMPMODE::GE>(cDelta, vDelta, ZERO_FLOAT_VALUE, preg);
        AscendC::Reg::CompareScalar<T, CMPMODE::LE>(cT1Le, vT1, ZERO_FLOAT_VALUE, preg);
        AscendC::Reg::Mul(vSq, vT1, vT1, preg);
        AscendC::Reg::Compare<T, CMPMODE::LE>(cT1Sq, vSq, vDelta, preg);
        AscendC::Reg::MaskOr(orT1, cT1Le, cT1Sq, preg);
        AscendC::Reg::CompareScalar<T, CMPMODE::GE>(cT2Ge, vT2, ZERO_FLOAT_VALUE, preg);
        AscendC::Reg::Mul(vSq, vT2, vT2, preg);
        AscendC::Reg::Compare<T, CMPMODE::LE>(cT2Sq, vSq, vDelta, preg);
        AscendC::Reg::MaskOr(orT2, cT2Ge, cT2Sq, preg);
        AscendC::Reg::MaskAnd(flagY, cDelta, orT1, preg);
        AscendC::Reg::MaskAnd(flagY, flagY, orT2, preg);

        // ── S8 mask = center ∨ isect（all_in 融合前置结构性施加；cnt 截断第一级循环上界）──
        AscendC::Reg::MaskOr(isect, flagX, flagY, preg);
        AscendC::Reg::MaskOr(finalM, center, isect, preg);
        AscendC::Reg::Select<T>(vOut, vOnes, vZeros, finalM);
        AscendC::Reg::StoreAlign(maskDst + i * repeatElm, vOut, preg);
    }
}

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskCompressVF — 单 lane 按 mask 有序压缩
//   调用阶段：Phase A3（步骤 2：经 CompressSingle/CompressLanes 压缩原始索引与 11 路属性入 bucket）
//             与 Phase B（常规路径 BoundFilterFused / fallback 路径 FallbackTileFilter 的粗压缩步骤
//             及步骤 4 最终 gauss_index、tile_depths 精压缩步骤）。
//   将 src 中对应 maskLane > 0 的元素按原顺序紧密写入 dst 前缀；硬件寄存器
//   SPR.AR 累计写出字节数（调用侧读取 AR / sizeof(T) 即得命中元素个数）。
//   同时用于索引 lane 与数据属性 lane 的压缩。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void FlashGaussianBuildMaskCompressVF(__ubuf__ T *dst, __ubuf__ T *src, __ubuf__ T *maskLane,
                                                         uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t repeatElm = GetVecLen() / sizeof(T);
    AscendC::Reg::RegTensor<T> srcReg;
    AscendC::Reg::RegTensor<T> maskRegT;
    AscendC::Reg::RegTensor<T> dstReg;
    AscendC::Reg::MaskReg preg;
    AscendC::Reg::MaskReg predMask;
    AscendC::Reg::UnalignReg ureg;
    AscendC::Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>(); // 命中计数累加器清零
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        preg = AscendC::Reg::UpdateMask<T>(sreg);
        AscendC::Reg::LoadAlign(srcReg, src + i * repeatElm);
        AscendC::Reg::LoadAlign(maskRegT, maskLane + i * repeatElm);
        AscendC::Reg::CompareScalar<T, CMPMODE::GT>(predMask, maskRegT, ZERO_FLOAT_VALUE, preg); // 谓词重建
        AscendC::Reg::GatherMask<T, AscendC::Reg::GatherMaskMode::STORE_REG>(dstReg, srcReg, predMask);
        AscendC::Reg::StoreUnAlign(dst, dstReg, ureg);
    }
    AscendC::Reg::StoreUnAlignPost(dst, ureg);
}


// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskGidxCountVF — 单遍统计命中 tile 行 [lo, hi) 的高斯数
//   调用阶段：Phase A1（步骤 2：逐 tile 行统计本批高斯命中数）。
//   在 vector 循环内直接生成索引 firstValue + i 并判断 (rmin_h < hi) && (rmax_h > lo)，
//   通过 GatherMask 写出到暂存区 dst，利用 SPR.AR / sizeof(T) 直接得到本行命中数，
//   无需单独 materialize mask tensor。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void FlashGaussianBuildMaskGidxCountVF(__ubuf__ T *dst, int32_t firstValue, __ubuf__ T *rminHSrc,
                                                          __ubuf__ T *rmaxHSrc, T lo, T hi, uint32_t count,
                                                          uint16_t repeatTimes)
{
    constexpr uint32_t repeatElm = GetVecLen() / sizeof(T);
    AscendC::Reg::RegTensor<T> vIdx, vRmin, vRmax;
    AscendC::Reg::RegTensor<T> dstReg;
    AscendC::Reg::MaskReg preg, cmpLo, cmpHi, pred;
    AscendC::Reg::UnalignReg ureg;
    AscendC::Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    AscendC::Reg::Arange(vIdx, static_cast<T>(firstValue));
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        preg = AscendC::Reg::UpdateMask<T>(sreg);
        AscendC::Reg::LoadAlign(vRmin, rminHSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vRmax, rmaxHSrc + i * repeatElm);
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(cmpLo, vRmin, hi, preg); // rmin_h < hi
        AscendC::Reg::CompareScalar<T, CMPMODE::GT>(cmpHi, vRmax, lo, preg); // rmax_h > lo
        AscendC::Reg::MaskAnd(pred, cmpLo, cmpHi, preg);
        AscendC::Reg::GatherMask<T, AscendC::Reg::GatherMaskMode::STORE_REG>(dstReg, vIdx, pred);
        AscendC::Reg::StoreUnAlign(dst, dstReg, ureg);
        AscendC::Reg::Adds(vIdx, vIdx, static_cast<T>(repeatElm), preg);
    }
    AscendC::Reg::StoreUnAlignPost(dst, ureg);
}

// ---------------------------------------------------------------------------
// FlashGaussianBuildMaskYBoundMaskVF — Y 区间与 2D bbox 联合粗过滤 mask
//   调用阶段：Phase B fallback 路径（FallbackTileFilter 步骤 1：非对齐或 NaN tileGridY 下的
//             Y 区间 + 2D bbox 联合粗过滤 mask 生成）。
//   将纵向重叠 (rmin_h < ty+ts) && (rmax_h > ty) 与 2D bbox 交集判定合并为单次 mask 输出，
//   供非对齐 / NaN tileGridY 走直接扫描原始输入路径时使用。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void FlashGaussianBuildMaskYBoundMaskVF(__ubuf__ T *maskDst, __ubuf__ T *rminWSrc,
                                                           __ubuf__ T *rminHSrc, __ubuf__ T *rmaxWSrc,
                                                           __ubuf__ T *rmaxHSrc, T tx, T ty, T ts, uint32_t count,
                                                           uint16_t repeatTimes)
{
    constexpr uint32_t repeatElm = GetVecLen() / sizeof(T);
    AscendC::Reg::RegTensor<T> vRminW, vRminH, vRmaxW, vRmaxH;
    AscendC::Reg::RegTensor<T> vS0, vS1, vS2, vS3, vOut, vOnes, vZeros, vTx, vTy, vTxTs, vTyTs;
    AscendC::Reg::MaskReg preg, cGt, cLt, selW, selH, cmpX, cmpY, allIn, yLo, yHi, ySpan, finalM;
    AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(vOnes, ONE_FLOAT_VALUE, pregAll);
    AscendC::Reg::Duplicate(vZeros, ZERO_FLOAT_VALUE, pregAll);
    AscendC::Reg::Duplicate(vTx, tx, pregAll);
    AscendC::Reg::Duplicate(vTy, ty, pregAll);
    AscendC::Reg::Duplicate(vTxTs, tx + ts, pregAll);
    AscendC::Reg::Duplicate(vTyTs, ty + ts, pregAll);
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        preg = AscendC::Reg::UpdateMask<T>(sreg);
        AscendC::Reg::LoadAlign(vRminW, rminWSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vRminH, rminHSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vRmaxW, rmaxWSrc + i * repeatElm);
        AscendC::Reg::LoadAlign(vRmaxH, rmaxHSrc + i * repeatElm);
        // ySpan = (rmin_h < ty+ts) ∧ (rmax_h > ty)
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(yLo, vRminH, ty + ts, preg);
        AscendC::Reg::CompareScalar<T, CMPMODE::GT>(yHi, vRmaxH, ty, preg);
        AscendC::Reg::MaskAnd(ySpan, yLo, yHi, preg);
        // all_in = (s1 > s0) ∧ (s3 > s2)（BoundMaskVF 同构）
        AscendC::Reg::CompareScalar<T, CMPMODE::GT>(cGt, vRminW, tx, preg);
        AscendC::Reg::Select<T>(vS0, vRminW, vTx, cGt);
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(cLt, vRmaxW, tx + ts, preg);
        AscendC::Reg::Select<T>(vS1, vRmaxW, vTxTs, cLt);
        AscendC::Reg::CompareScalar<T, CMPMODE::GT>(cGt, vRminH, ty, preg);
        AscendC::Reg::Select<T>(vS2, vRminH, vTy, cGt);
        AscendC::Reg::CompareScalar<T, CMPMODE::LT>(cLt, vRmaxH, ty + ts, preg);
        AscendC::Reg::Select<T>(vS3, vRmaxH, vTyTs, cLt);
        AscendC::Reg::Compare<T, CMPMODE::GT>(cmpX, vS1, vS0, preg);
        AscendC::Reg::Compare<T, CMPMODE::GT>(cmpY, vS3, vS2, preg);
        AscendC::Reg::MaskAnd(allIn, cmpX, cmpY, preg);
        AscendC::Reg::MaskAnd(finalM, ySpan, allIn, preg);
        AscendC::Reg::Select<T>(vOut, vOnes, vZeros, finalM);
        AscendC::Reg::StoreAlign(maskDst + i * repeatElm, vOut, preg);
    }
}

// ===========================================================================
// class FlashGaussianBuildMaskKernel<T> — normal 主模板（tilingKey=0）
// ===========================================================================
template <typename T>
class FlashGaussianBuildMaskKernel {
public:
    __aicore__ inline FlashGaussianBuildMaskKernel()
    {
    }

    // -----------------------------------------------------------------------
    // Init — Kernel 初始化
    //   调用阶段：Kernel 初始化阶段（normal 主模板启动后、Process 执行前调用一次；
    //             依次完成：① blockDim 校验与本核 Phase B 长短核任务段映射 →
    //             ② 7 输入 / 3 输出 GM 与 tile 行分桶 User Workspace 绑定 →
    //             ③ UB TBuf 分配与硬件同步事件申请）。
    // -----------------------------------------------------------------------
    __aicore__ inline void Init(GM_ADDR means2d, GM_ADDR opacity, GM_ADDR conics, GM_ADDR covars2d, GM_ADDR depths,
                                GM_ADDR cnt, GM_ADDR tile_grid, GM_ADDR workspace, GM_ADDR tile_sum,
                                GM_ADDR tile_depths, GM_ADDR gauss_index,
                                const FlashGaussianBuildMaskTilingData *tilingData, TPipe *pipe)
    {
        // ── PreInit：blockDim 非零校验 + 长短核任务段映射 ──
        ASSERT((tilingData->blockDim != 0) && "Block Dim can not be Zero!");
        td_ = tilingData;
        blockIndex = GetBlockIdx();
        if (blockIndex < td_->numLcore) { // 长核段
            taskNum_ = td_->taskNumPerLcore;
            taskStart_ = static_cast<uint32_t>(blockIndex) * td_->taskNumPerLcore;
        } else { // 短核段
            taskNum_ = td_->taskNumPerScore;
            taskStart_ = td_->numLcore * td_->taskNumPerLcore +
                         (static_cast<uint32_t>(blockIndex) - td_->numLcore) * td_->taskNumPerScore;
        }
        curBcIdx_ = UINT32_MAX;
        curTaskIdx_ = 0;
        curValidLen_ = 0;
        gatherStartIndex = 0;
        boundHitsStaging_ = 0;
        fineHitsStaging_ = 0;

        batchSize = td_->batchSize;
        cameraNum = td_->cameraNum;
        numTile = td_->numTile;
        gaussNum = td_->gaussNum;
        gaussNumPerLoop = td_->gaussNumPerLoop;
        imageWidth = td_->imageWidth; // Float 属性 fp32 直传（§6）
        imageHeight = td_->imageHeight;
        tileSize = td_->tileSize;                     // Int 属性转 fp32（§6）
        bbox_mult2 = static_cast<T>(td_->bbox_mult2); // FastGS紧凑盒预乘系数（host 侧已算好 2×bbox_mult，此处仅读取）

        // ── GM 绑定（Interface.md「算子原型」顺序）──
        uint64_t baseGaussSize = static_cast<uint64_t>(batchSize) * cameraNum * gaussNum; // B·C·N
        means2dGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(means2d), baseGaussSize * 2);
        opacityGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(opacity), baseGaussSize);
        conicsGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(conics), baseGaussSize * 3);
        covars2dGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(covars2d), baseGaussSize * 3);
        depthsGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(depths), baseGaussSize);
        cntGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cnt), static_cast<uint64_t>(batchSize) * cameraNum);
        tilegridGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(tile_grid), static_cast<uint64_t>(numTile) * 2);
        // tile 行分桶布局 scalar（与 Host Tiling workspace 分配公式按实际启用核数 td_->blockDim 逐项对齐）
        Rq_ = static_cast<uint32_t>((imageHeight + tileSize - 1.0f) / tileSize) + 1;
        blockDimWork = td_->blockDim;
        bucketTotalLenIdx_ = blockDimWork;
        bucketOffsetRowStride_ = (blockDimWork + 1U + 7U) & ~7U; // 与 host workspace 公式逐位一致
        laneStride_ = ((static_cast<uint64_t>(gaussNum) + 7) & ~7ULL) +
                      static_cast<uint64_t>(blockDimWork) * 8U; // per-core 32B pad（动态核数）
        BCR_ = static_cast<uint64_t>(batchSize) * cameraNum * Rq_;
        coreRowCountBase_ = ((BCR_ * GATHER_NUM_SLOTS * laneStride_ + 7) & ~7ULL);
        coreRowCountStride_ = ((BCR_ + 7) & ~7ULL);
        bucketOffsetBase_ = coreRowCountBase_ + static_cast<uint64_t>(blockDimWork) * coreRowCountStride_;
        gathermaskGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(workspace),
                                     coreRowCountBase_ + static_cast<uint64_t>(td_->blockDim) * coreRowCountStride_ +
                                         BCR_ * bucketOffsetRowStride_); // tile 行分桶 User Workspace

        gaussindexGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gauss_index), baseGaussSize * numTile);
        tiledepthsGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(tile_depths), baseGaussSize * numTile);
        tilesumGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tile_sum),
                                  static_cast<uint64_t>(batchSize) * cameraNum * numTile);
        // GM 自然边界（OOB 裁剪用：Ceil8 对齐尾批越过张量末端触发 GM overflow 检查）
        means2dEnd_ = baseGaussSize * 2;
        opacityEnd_ = baseGaussSize;
        conicsEnd_ = baseGaussSize * 3;
        covars2dEnd_ = baseGaussSize * 3;
        depthsEnd_ = baseGaussSize;


        // ── TBuf 分配（baseBufferSize = gaussNumPerLoop × 4B）：Input 11 + Mask 1 + Computing 11
        //    + GatherIndex 1 + Dst2 5，与 UB_GAUSS_LANE_NUM 一致 ──
        pipe_ = pipe;
        uint64_t baseBufferSize = static_cast<uint64_t>(gaussNumPerLoop) * FLOAT_SIZE;
        pipe_->InitBuffer(InputTensorBuffer, static_cast<uint32_t>(baseBufferSize) * INPUT_BUFFER_NUM);
        pipe_->InitBuffer(MaskTensorBuffer, static_cast<uint32_t>(baseBufferSize));
        pipe_->InitBuffer(ComputingTensorBuffer, static_cast<uint32_t>(baseBufferSize) * COMPUTE_BUFFER_NUM);
        pipe_->InitBuffer(GatherIndexTensorBuffer, static_cast<uint32_t>(baseBufferSize));
        pipe_->InitBuffer(Dst2TensorBuffer, static_cast<uint32_t>(baseBufferSize) * DST2_BUFFER_NUM);
        pipe_->InitBuffer(TileSumTensorBuffer, TILE_SUM_BUF_ELEMS * sizeof(int32_t)); // 固定容量计数 lane
        pipe_->InitBuffer(CountAccBuffer, static_cast<uint32_t>(2 * COUNT_ACC_ROW_CAP * sizeof(int32_t)));
        pipe_->InitBuffer(BatchPrefixBuffer, (batchSize * cameraNum + 1) * sizeof(int32_t));

        InputTensor = InputTensorBuffer.Get<T>();
        MaskTensor = MaskTensorBuffer.Get<T>();
        ComputingTensor = ComputingTensorBuffer.Get<T>();
        GatherIndexTensor = GatherIndexTensorBuffer.Get<T>();
        Dst2Tensor = Dst2TensorBuffer.Get<T>();
        TileSumTensor = TileSumTensorBuffer.Get<int32_t>();
        CountAcc = CountAccBuffer.Get<T>(); // float 计数 lane（≤2^24 精确；MTE 直写 coreRowCount）
        BatchPrefix = BatchPrefixBuffer.Get<int32_t>();

        // ── 事件 ID 预取（A5 规范：FetchEventID 动态获取，禁止硬编码 EVENT_ID）──
        evMte2V_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        evVmte2_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        evVmte3_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        evMte3V_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    }

    // -----------------------------------------------------------------------
    // Process — 主执行入口
    //   调用阶段：Kernel 主执行调度阶段（Init 完成后调用一次；依次调度 Phase A
    //             多核 tile 行分桶与 Phase B 逐 tile 融合过滤输出）。
    //   Phase A：PhaseA1（计数）→ 同步 → PhaseA2（前缀偏移）→ 同步 → PhaseA3（写入行 bucket）→ 同步；
    //   Phase B：先按行候选数重划各核 tile 段（RebalancePhaseBTasks），再遍历本核分配的 (view, tile) 任务，
    //            执行 bucket 过滤或 fallback 过滤，并分块写回 tile_sum。
    // -----------------------------------------------------------------------
    __aicore__ inline void Process()
    {
        // ── Phase A：多核协作按 tile 行分桶（每步后 SyncBarrier 保证 GM 跨核可见）──
        // A1：均分全局 batch，计算 2D bbox 并统计每核命中各 tile 行的精确高斯数 → coreRowCount
        PhaseA1();
        SyncBarrier();
        // A2：并行对 coreRowCount 求跨核前缀和，生成各核写起点 W 与 bucket 总长 L → bucketOffset
        PhaseA2();
        SyncBarrier();
        // A3：按与 A1 相同 batch 重扫，将命中的 12 路属性与索引压缩写入 tile 行 bucket
        //     （核内片段紧密排列，每核每行末尾补 -1.0f sentinel）
        PhaseA3();
        SyncBarrier();

        // ── Phase B：逐 tile 融合过滤与结果输出 ──
        // B1：按行候选数重划各核 tile 段（无 tile 任务的核由下方循环自然跳过）
        RebalancePhaseBTasks();

        // B2：初始化 tile_sum 攒批写回计数与本核 flat (view, tile) 增量坐标
        uint32_t tileSumLaneCnt = 0;           // 当前暂存块内已累计的 tile_sum 个数
        uint32_t tileSumLaneBase = taskStart_; // 当前暂存块对应的起始 flat task 索引
        const uint32_t taskEnd = taskStart_ + taskNum_;
        // B3：遍历本核分配的 (view, tile) 任务，逐 tile 过滤并写出 gauss_index / tile_depths
        uint32_t bcIdx = taskStart_ / numTile; // 当前 view 下标（循环末增量更新，避免每轮除/模）
        uint32_t tIdx = taskStart_ % numTile;  // 当前 tile 下标
        // 行段缓冲（Phase B 独占 Dst2 平面区：lane0=tx 缓冲, lane1=per-tile 前缀；
        // Phase A 的 Dst2 用途已随 SyncBarrier 结束，无冲突）
        LocalTensor<T> txBuf = Dst2Tensor[0];
        LocalTensor<T> preBuf = Dst2Tensor[gaussNumPerLoop];
        uint32_t task = taskStart_;
        while (task < taskEnd) {
            // 读取当前 tile 左上角坐标 (ty, tx) 并按行对齐情况分流过滤
            const float tileGridY = tilegridGM.GetValue(tIdx * 2);
            const float tileGridX = tilegridGM.GetValue(tIdx * 2 + 1);
            const bool nanTy = !(tileGridY == tileGridY);
            if (!nanTy && (tileGridY + tileSize <= ZERO_FLOAT_VALUE || tileGridY >= imageHeight)) {
                // 分支 1：tile 纵向完全超出图像范围 [0, imageHeight)，跳过过滤（命中数保持 0）
                gatherStartIndex = 0;
                TileSumTensor.SetValue(tileSumLaneCnt, static_cast<int32_t>(gatherStartIndex));
                tileSumLaneCnt++;
                if (tileSumLaneCnt == TILE_SUM_BUF_ELEMS || task + 1 == taskEnd) {
                    CopyOutTileSum(tileSumLaneBase, tileSumLaneCnt);
                    tileSumLaneBase = task + 1;
                    tileSumLaneCnt = 0;
                }
                task++;
                tIdx++;
                if (tIdx == numTile) {
                    tIdx = 0;
                    bcIdx++;
                }
                continue;
            }
            const float qf = tileGridY / tileSize;
            const uint32_t q = (tileGridY > ZERO_FLOAT_VALUE) ? static_cast<uint32_t>(qf) : 0u;
            const bool aligned = !nanTy && (tileGridY == static_cast<float>(q) * tileSize);
            if (!aligned) {
                // 分支 3（fallback）：非对齐或 NaN tileGridY，直接扫描该 view 原始输入完成过滤与写出
                curBcIdx_ = bcIdx;
                curTaskIdx_ = task - taskStart_;
                gatherStartIndex = 0;
                FallbackTileFilter(bcIdx, tileGridX, tileGridY);
                // B4：暂存本 tile 命中总数到 TileSumTensor，攒满 buffer 或到达段末时批量写回 GM tile_sum
                TileSumTensor.SetValue(tileSumLaneCnt, static_cast<int32_t>(gatherStartIndex));
                tileSumLaneCnt++;
                if (tileSumLaneCnt == TILE_SUM_BUF_ELEMS || task + 1 == taskEnd) {
                    CopyOutTileSum(tileSumLaneBase, tileSumLaneCnt);
                    tileSumLaneBase = task + 1;
                    tileSumLaneCnt = 0;
                }
                task++;
                tIdx++;
                if (tIdx == numTile) {
                    tIdx = 0;
                    bcIdx++;
                }
                continue;
            }
            // 对齐 tile → 聚合同 (bcIdx, q) 连续行段（每 tile 的 ty/tx 恰好读一次）
            uint32_t runCount = 0;
            uint32_t runTIdx = tIdx;
            uint32_t runTask = task;
            while (runTask < taskEnd && runCount < gaussNumPerLoop) {
                const float ty2 = (runCount == 0) ? tileGridY : tilegridGM.GetValue(runTIdx * 2);
                const float tx2 = (runCount == 0) ? tileGridX : tilegridGM.GetValue(runTIdx * 2 + 1);
                const bool n2 = !(ty2 == ty2);
                const float qf2 = ty2 / tileSize;
                const uint32_t q2 = (ty2 > ZERO_FLOAT_VALUE) ? static_cast<uint32_t>(qf2) : 0u;
                const bool al2 = !n2 && (ty2 == static_cast<float>(q2) * tileSize) && (q2 == q);
                if (!al2) {
                    break;
                }
                txBuf.SetValue(static_cast<int32_t>(runCount), tx2);
                runCount++;
                runTIdx++;
                runTask++;
                if (runTIdx == numTile) {
                    break; // 视图边界（下一任务属新视图/新桶）
                }
            }
            ProcessRowRun(bcIdx, q, tileGridY, tIdx, runCount, txBuf, preBuf);
            for (uint32_t j = 0; j < runCount; ++j) {
                gatherStartIndex = static_cast<uint32_t>(preBuf.GetValue(static_cast<int32_t>(j)));
                TileSumTensor.SetValue(tileSumLaneCnt, static_cast<int32_t>(gatherStartIndex));
                tileSumLaneCnt++;
                if (tileSumLaneCnt == TILE_SUM_BUF_ELEMS || task + j + 1 == taskEnd) {
                    CopyOutTileSum(tileSumLaneBase, tileSumLaneCnt);
                    tileSumLaneBase = task + j + 1;
                    tileSumLaneCnt = 0;
                }
            }
            task += runCount;
            tIdx += runCount;
            if (tIdx >= numTile) {
                tIdx -= numTile;
                bcIdx++;
            }
        }
    }

private:
    // =======================================================================
    // Phase B 按行候选数 L 加权的 tile 负载均衡
    //   Phase B 每 tile 成本 ∝ 所在行 bucket 候选数 L(row)；按 tile 数均分时稠密行
    //   所在核负载可达均值 3×。各核独立计算权重边界，
    //   重划 taskStart_/taskNum_；输出为绝对任务寻址，不改变结果布局与顺序。
    // =======================================================================
    __aicore__ inline void LoadBucketLenTable()
    {
        // 一次多块 MTE2 读全部 offset 行（rowStride×4B 天然 32B 对齐）→ ComputingTensor；
        // L 列 = base + bucketTotalLenIdx_。BCR × rowStride × 4B 远小于 Computing 容量。
        bucketLenTable_ = (__ubuf__ T *)ComputingTensor.GetPhyAddr() + bucketTotalLenIdx_;
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams p{static_cast<uint16_t>(BCR_), static_cast<uint32_t>(FLOAT_SIZE * bucketOffsetRowStride_), 0,
                            0, 0};
        DataCopyPad(ComputingTensor, gathermaskGM[bucketOffsetBase_], p, DataCopyPadExtParams<T>{false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }

    // 返回首个 flat task 索引 idx 使 cumWeight(idx) >= target（cumWeight(0)=0）
    //   同行 tile 权重相同（均为 L(row)），按行解析式 k = ceil((target-acc)/len)。
    __aicore__ inline uint32_t TaskWeightBoundary(uint64_t target, uint64_t totalWeight, uint32_t gridY, uint32_t gridX,
                                                  uint32_t tailTasks)
    {
        if (target == 0U) {
            return 0U;
        }
        if (target >= totalWeight) {
            return td_->taskTotal; // 末核：尾部零权 tile 归入，保证全覆盖
        }
        uint64_t acc = 0;
        uint32_t task = 0;
        const uint32_t views = td_->taskTotal / numTile;
        for (uint32_t v = 0; v < views; ++v) {
            for (uint32_t r = 0; r < gridY; ++r) {
                const uint64_t len = static_cast<uint64_t>(
                    static_cast<uint32_t>(bucketLenTable_[(v * Rq_ + r) * bucketOffsetRowStride_]));
                if (len > 0U && target <= acc + len * gridX) {
                    const uint64_t k = (target - acc + len - 1U) / len;
                    return task + static_cast<uint32_t>(k);
                }
                acc += len * gridX;
                task += gridX;
            }
            if (tailTasks > 0U) {
                const uint64_t len = static_cast<uint64_t>(
                    static_cast<uint32_t>(bucketLenTable_[(v * Rq_ + gridY) * bucketOffsetRowStride_]));
                if (len > 0U && target <= acc + len * tailTasks) {
                    const uint64_t k = (target - acc + len - 1U) / len;
                    return task + static_cast<uint32_t>(k);
                }
                acc += len * tailTasks;
                task += tailTasks;
            }
        }
        return task;
    }

    __aicore__ inline void RebalancePhaseBTasks()
    {
        const uint64_t taskTotal = static_cast<uint64_t>(td_->taskTotal);
        const uint64_t cores = static_cast<uint64_t>(blockDimWork);
        if (taskTotal <= cores) {
            return; // tile 数不多于核数：每核 ≤1 tile
        }
        const uint32_t gridY = (Rq_ > 1U) ? (Rq_ - 1U) : 0U;
        if (gridY == 0U || numTile < gridY) {
            return;
        }
        const uint32_t gridX = numTile / gridY;
        const uint32_t tailTasks = numTile - gridY * gridX;
        if (BCR_ * bucketOffsetRowStride_ > static_cast<uint64_t>(COMPUTE_BUFFER_NUM) * gaussNumPerLoop) {
            return; // offset 表超出 Computing 容量：保持静态划分
        }
        // 小规模跳过：候选总量小时每 tile 成本低，L 表读取与同步开销超过均衡收益
        //   （950PR 实测 N·Rq < 4.0M 的用例净负收益或持平）
        if (static_cast<uint64_t>(gaussNum) * Rq_ < REBALANCE_MIN_WORK) {
            return;
        }
        LoadBucketLenTable();
        uint64_t totalWeight = 0;
        for (uint64_t vr = 0; vr < BCR_; ++vr) {
            const uint64_t len =
                static_cast<uint64_t>(static_cast<uint32_t>(bucketLenTable_[vr * bucketOffsetRowStride_]));
            totalWeight += len * static_cast<uint64_t>((vr % Rq_ == gridY) ? tailTasks : gridX);
        }
        if (totalWeight == 0U) {
            return;
        }
        const uint64_t lo = totalWeight * blockIndex / cores;
        const uint64_t hi = totalWeight * (blockIndex + 1U) / cores;
        const uint32_t begin = TaskWeightBoundary(lo, totalWeight, gridY, gridX, tailTasks);
        const uint32_t end = TaskWeightBoundary(hi, totalWeight, gridY, gridX, tailTasks);
        taskStart_ = begin;
        taskNum_ = end - begin;
    }

    // =======================================================================
    // SyncBarrier — Phase A 阶段间全核 barrier
    //   调用阶段：Phase A 阶段间全核同步步骤（在 Process 中分别于 PhaseA1→PhaseA2、
    //             PhaseA2→PhaseA3、PhaseA3→Phase B 三处边界调用）。
    //   等待本核 MTE3 落盘 → 清空/失效 data cache 使写结果跨核可见 → 全核 SyncAll 同步。
    // =======================================================================
    __aicore__ inline void SyncBarrier()
    {
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_); // 等待本核 MTE3 全部写完 GM
        PipeBarrier<PIPE_ALL>();
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
            gathermaskGM);
        AscendC::SyncAll<true>();
    }

    // =======================================================================
    // ClampCnt — 将 view 有效高斯数 cnt 钳位到合法范围 [0, gaussNum]
    //   调用阶段：Phase A1 / Phase A3（全局 batch 划分与逐批扫描前读取 view 有效高斯数）及
    //             Phase B fallback 路径（FallbackTileFilter 初始化读取 view 有效高斯数）。
    // =======================================================================
    __aicore__ inline uint32_t ClampCnt(int32_t cv)
    {
        uint32_t c = (cv > 0) ? static_cast<uint32_t>(cv) : 0u;
        return (c > gaussNum) ? gaussNum : c;
    }

    // =======================================================================
    // BuildBatchPartition — 全局批划分（view-major 批表 + 核连续划分）
    // 批 = 视图内 gaussNumPerLoop 连续段；T = Σ_v ceil(cnt_v/GPL)。
    // 每核分得连续批区间（核 c: [c·perCore, min((c+1)·perCore, T))）→
    // A1/A3 划分一致（确定性重扫），桶片段按（核升序，批序）保持原始序。
    // =======================================================================
    __aicore__ inline void BuildBatchPartition()
    {
        const uint32_t views = batchSize * cameraNum;
        uint32_t acc = 0;
        for (uint32_t v = 0; v < views; ++v) {
            BatchPrefix.SetValue(v, static_cast<int32_t>(acc));
            acc += (ClampCnt(cntGM.GetValue(v)) + gaussNumPerLoop - 1) / gaussNumPerLoop;
        }
        BatchPrefix.SetValue(views, static_cast<int32_t>(acc));

        // 批数<核数时的行组分解：T < 核数时按行组二次并行（A3 行循环是单核串行
        // 560 次 VF 调用级开销的主导项，T<核数时大量核闲置）。
        // 每核 1 任务，任务号 = 批号×G + 组号（batch-major 编码 → bucketOffset
        // 槽位序 = 批号升序 = 桶内原始序，Phase A2 / Phase B 无需改动）。
        // 本核批区间坍缩为单批，行区间 = 本组行；闲置核空批区间 → coreRowCount 零条带。
        // G 上限 8（每批被 G 核重复载入/GetRect 的冗余度约束）；
        // G=1（含 T ≥ 核数）走原路径，大 N 行为零改动。
        taskG_ = 1u;
        rowStart_ = 0u;
        rowEnd_ = Rq_;
        if (acc > 0 && static_cast<uint64_t>(acc) < blockDimWork) {
            uint32_t g = static_cast<uint32_t>(blockDimWork / acc);
            const uint32_t gCap = (Rq_ < 8u) ? Rq_ : 8u;
            if (g > gCap) {
                g = gCap;
            }
            if (g >= 2u) {
                taskG_ = g;
                rowsPerGroup_ = (Rq_ + g - 1u) / g;
                totalTasks_ = static_cast<uint64_t>(acc) * g;
                if (static_cast<uint64_t>(blockIndex) < totalTasks_) {
                    const uint64_t b = static_cast<uint64_t>(blockIndex) / g;
                    const uint32_t grp = static_cast<uint32_t>(blockIndex) % g;
                    curBatchStart_ = b;
                    curBatchEnd_ = b + 1;
                    rowStart_ = grp * rowsPerGroup_;
                    rowEnd_ = (rowStart_ + rowsPerGroup_ < Rq_) ? (rowStart_ + rowsPerGroup_) : Rq_;
                } else {
                    curBatchStart_ = acc; // 闲置核：空批区间
                    curBatchEnd_ = acc;
                    rowStart_ = 0u;
                    rowEnd_ = 0u;
                }
                return;
            }
        }

        // 原路径（G=1）：核连续批区间 × 全行
        const uint64_t perCore = (static_cast<uint64_t>(acc) + blockDimWork - 1) / blockDimWork;
        curBatchStart_ = blockIndex * perCore;
        if (curBatchStart_ > static_cast<uint64_t>(acc)) {
            curBatchStart_ = acc;
        }
        curBatchEnd_ = (curBatchStart_ + perCore < static_cast<uint64_t>(acc)) ? curBatchStart_ + perCore :
                                                                                 static_cast<uint64_t>(acc);
    }

    // =======================================================================
    // DecodeBatch — 全局批号 → (视图号, 视图内批序)
    // =======================================================================
    __aicore__ inline void DecodeBatch(uint64_t b, uint32_t &v, uint32_t &loopIdx)
    {
        const uint32_t views = batchSize * cameraNum;
        uint32_t vv = 0;
        while (vv + 1 < views && static_cast<uint64_t>(BatchPrefix.GetValue(vv + 1)) <= b) {
            ++vv;
        }
        v = vv;
        loopIdx = static_cast<uint32_t>(b - static_cast<uint64_t>(BatchPrefix.GetValue(vv)));
    }

    // =======================================================================
    // BucketLaneBase — 计算 tile 行 bucket (view v, tileRow r, slot lane) 在 User Workspace 中的起始偏移
    //   调用阶段：Phase A3（步骤 2：计算 12 路 bucket slot 写入基址）与 Phase B 常规路径
    //             （CopyInFromBucket：计算第 q 行 bucket 搬入基址）。
    // =======================================================================
    __aicore__ inline uint64_t BucketLaneBase(uint32_t v, uint32_t r, uint32_t lane) const
    {
        return ((static_cast<uint64_t>(v) * Rq_ + r) * GATHER_NUM_SLOTS + lane) * laneStride_;
    }

    // =======================================================================
    // CopyBucketOut — 将 UB 中 len 个 fp32 元素以 1B 粒度写入 GM bucket 的 gmOffset 处
    //   调用阶段：Phase A3（步骤 2：将压缩后的单路属性/原始索引及段尾 -1.0f sentinel 写入 GM tile 行 bucket）。
    // =======================================================================
    __aicore__ inline void CopyBucketOut(uint64_t gmOffset, const LocalTensor<T> &src, uint32_t len)
    {
        if (len == 0) {
            return;
        }
        DataCopyParams copyParams{1, static_cast<uint16_t>(len * FLOAT_SIZE), 0, 0};
        DataCopyPad(gathermaskGM[gmOffset], src, copyParams);
    }

    // =======================================================================
    // FlushViewRowCounts — 将 CountAcc[0..rCnt) 写回本核在 coreRowCount 表中对应 view 行窗的位置
    //   调用阶段：Phase A1（步骤 2：在切换 view 或当前行窗 batch 遍历结束时，将 CountAcc 中累计的
    //             单 view 行窗命中计数刷回 GM coreRowCount 表）。
    //   rCnt ≤ COUNT_ACC_ROW_CAP (384)，单次写字节数 ≤ 1536 B（远小于 uint16 上限）。
    // =======================================================================
    __aicore__ inline void FlushViewRowCounts(uint32_t viewIdx, uint32_t rBase, uint32_t rCnt)
    {
        SetFlag<HardEvent::V_MTE3>(evVmte3_);
        WaitFlag<HardEvent::V_MTE3>(evVmte3_);
        const uint64_t dstOffset =
            coreRowCountBase_ + blockIndex * coreRowCountStride_ + static_cast<uint64_t>(viewIdx) * Rq_ + rBase;
        DataCopyParams cpCounts{1, static_cast<uint16_t>(rCnt * FLOAT_SIZE), 0, 0};
        DataCopyPad(gathermaskGM[dstOffset], CountAcc, cpCounts);
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    // =======================================================================
    // PhaseA1 — 统计每核在各 (view, tileRow) bucket 中命中的高斯数（精确值；核边界 8 对齐由 A2 进行）
    //   调用阶段：Phase A 第 1 阶段（Process 首步，完成后经 SyncBarrier 进入 PhaseA2）。
    //   1. 复用空闲的 ComputingTensor 分块将本核独占的 coreRowCount 行清零（每块 ≤ 32 KB）；
    //   2. 按最多 COUNT_ACC_ROW_CAP (384) 行的窗口遍历所有 tile 行：扫描本核所辖 batch，
    //      计算高斯 bbox（GetRect），用 GidxCountVF 统计每行命中数并累加 hits
    //      至 CountAcc，view 切换或结束时刷回 GM 的 coreRowCount 表。
    // =======================================================================
    __aicore__ inline void PhaseA1()
    {
        BuildBatchPartition();
        // 分块清零本核独占的 coreRowCount 行，覆盖本核未分配到的 view
        const uint32_t computeCapElems = COMPUTE_BUFFER_NUM * gaussNumPerLoop;
        const uint32_t zeroChunkCap =
            (computeCapElems < CORE_ROW_COUNT_CHUNK_ELEMS) ? computeCapElems : CORE_ROW_COUNT_CHUNK_ELEMS;
        const uint32_t initZeroElems = (coreRowCountStride_ < static_cast<uint64_t>(zeroChunkCap)) ?
                                           static_cast<uint32_t>(coreRowCountStride_) :
                                           zeroChunkCap;
        if (initZeroElems > 0) {
            Duplicate(ComputingTensor, ZERO_FLOAT_VALUE, static_cast<int32_t>(initZeroElems));
            SetFlag<HardEvent::V_MTE3>(evVmte3_);
            WaitFlag<HardEvent::V_MTE3>(evVmte3_);
            for (uint64_t zOff = 0; zOff < coreRowCountStride_; zOff += zeroChunkCap) {
                const uint64_t rem = coreRowCountStride_ - zOff;
                const uint32_t chunk =
                    (rem < static_cast<uint64_t>(zeroChunkCap)) ? static_cast<uint32_t>(rem) : zeroChunkCap;
                DataCopyParams cpZ{1, static_cast<uint16_t>(chunk * FLOAT_SIZE), 0, 0};
                DataCopyPad(gathermaskGM[coreRowCountBase_ + blockIndex * coreRowCountStride_ + zOff], ComputingTensor,
                            cpZ);
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }

        constexpr uint32_t vl = GetVecLen() / sizeof(T);
        // CountAcc buffer 容量固定为 COUNT_ACC_ROW_CAP (384) 行，按 tile 行窗口 [rBase, rBase+rCnt) 分轮统计并刷回
        // coreRowCount
        for (uint32_t rBase = rowStart_; rBase < rowEnd_; rBase += COUNT_ACC_ROW_CAP) {
            const uint32_t rCnt = (rowEnd_ - rBase < COUNT_ACC_ROW_CAP) ? (rowEnd_ - rBase) : COUNT_ACC_ROW_CAP;
            uint32_t lastA1View = 0xFFFFFFFFu;
            // 按批处理高斯
            for (uint64_t b = curBatchStart_; b < curBatchEnd_; ++b) {
                uint32_t v = 0;
                uint32_t loopIdx = 0;
                DecodeBatch(b, v, loopIdx);
                if (v != lastA1View) {
                    if (lastA1View != 0xFFFFFFFFu) {
                        FlushViewRowCounts(lastA1View, rBase, rCnt);
                    }
                    for (uint32_t dr = 0; dr < rCnt; ++dr) {
                        CountAcc.SetValue(dr, ZERO_FLOAT_VALUE);
                    }
                    lastA1View = v;
                }
                curBcIdx_ = v;
                cntGaussNum = ClampCnt(cntGM.GetValue(v));
                ComputingCurGaussNum(cntGaussNum);
                GetComputeLength(loopIdx);
                CopyInViewPhase1(loopIdx);
                GetRect(loopIdx);
                CopyInViewPhase2(loopIdx);
                for (uint32_t dr = 0; dr < rCnt; ++dr) {
                    const uint32_t r = rBase + dr;
                    const float lo = static_cast<float>(r) * tileSize;
                    const float hi = lo + tileSize;
                    const uint16_t rep = static_cast<uint16_t>((curValidLen_ + vl - 1) / vl);
                    asc_vf_call<FlashGaussianBuildMaskGidxCountVF<T>>(
                        (__ubuf__ T *)Dst2Tensor[taskNumPerCurLoop * 0].GetPhyAddr(),
                        static_cast<int32_t>(loopIdx) * static_cast<int32_t>(gaussNumPerLoop),
                        (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMIN_H].GetPhyAddr(),
                        (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMAX_H].GetPhyAddr(), static_cast<T>(lo),
                        static_cast<T>(hi), curValidLen_, rep);
                    // 读取专用寄存器 SPR.AR 中 GatherMask 累计写出的字节数，除以 sizeof(T) 得到本行命中高斯数
                    countStaging_ =
                        static_cast<uint32_t>(AscendC::Reg::GetSpr<AscendC::SpecialPurposeReg::AR>()) / sizeof(T);
                    const uint32_t hits = countStaging_;
                    // 精确累计：核内片段（行×批）紧密写桶，Ceil8 仅在 A2 的核边界进行
                    CountAcc.SetValue(dr, CountAcc.GetValue(dr) + static_cast<T>(hits));
                }
            }
            if (lastA1View != 0xFFFFFFFFu) {
                FlushViewRowCounts(lastA1View, rBase, rCnt);
            }
        }
    }

    // =======================================================================
    // PhaseA2 — 汇总每个 (view, tileRow) 的跨核前缀偏移 W 与 bucket 总长 L
    //   调用阶段：Phase A 第 2 阶段（PhaseA1 同步完成后执行，汇总跨核前缀偏移，
    //             完成后经 SyncBarrier 进入 PhaseA3）。
    //   各核按 stride blockDimWork 分摊全部 BCR_ 行；复用 Dst2Tensor：
    //   - 读区 [0, blockDimWork*8)：以 MTE2 按 32B 间距读入各核在 coreRowCount 中的计数
    //     （跨核标量读不可靠：实测非确定性丢失他核计数）；
    //   - 写区 [gaussNumPerLoop, gaussNumPerLoop+bucketOffsetRowStride_)：每核计数按 Ceil8 求前缀和，
    //     写出各核写起点 W 及总长 L（下标 bucketTotalLenIdx_），再以 MTE3 整行写回 GM 的 bucketOffset 表。
    //   （跨核表读写均走 MTE2/MTE3，避免 scalar 读写在多核场景下的 cache 一致性问题）
    // =======================================================================
    __aicore__ inline void PhaseA2()
    {
        for (uint64_t vr = blockIndex; vr < BCR_; vr += blockDimWork) {
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            SetFlag<HardEvent::V_MTE2>(evVmte2_);
            WaitFlag<HardEvent::V_MTE2>(evVmte2_);
            for (uint32_t c = 0; c < blockDimWork; ++c) {
                DataCopyParams cpW2{1, static_cast<uint16_t>(FLOAT_SIZE), 0, 0};
                DataCopyPad(Dst2Tensor[c * 8], gathermaskGM[coreRowCountBase_ + c * coreRowCountStride_ + vr], cpW2,
                            DataCopyPadParams{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);
            // 前缀构造 bucketOffset 条带（Dst2 lane1）→ MTE3 单块写出
            // （跨核标量写不可靠，实测 ST 多视图非确定性丢写）
            T acc = ZERO_FLOAT_VALUE;
            for (uint32_t c = 0; c < blockDimWork; ++c) {
                Dst2Tensor.SetValue(static_cast<int32_t>(gaussNumPerLoop + c), acc);
                acc += static_cast<T>(Ceil8(static_cast<uint32_t>(
                    Dst2Tensor.GetValue(static_cast<int32_t>(c * 8))))); // 核边界 Ceil8（核内片段打包）
            }
            Dst2Tensor.SetValue(static_cast<int32_t>(gaussNumPerLoop + bucketTotalLenIdx_), acc);
            SetFlag<HardEvent::V_MTE3>(evVmte3_);
            WaitFlag<HardEvent::V_MTE3>(evVmte3_);
            DataCopyParams cpT2{1, static_cast<uint16_t>(bucketOffsetRowStride_ * FLOAT_SIZE), 0, 0};
            DataCopyPad(gathermaskGM[bucketOffsetBase_ + vr * bucketOffsetRowStride_], Dst2Tensor[gaussNumPerLoop],
                        cpT2);
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
    }

    // =======================================================================
    // FillRowSentinel — 本核在视图 v 当前行窗各行 bucket 的片段尾补齐到 8 对齐。
    //   核内片段紧密排列（游标 = W + Σhits），片段末端 [cursor, Ceil8(cursor)) 用 −1 填充
    //   （bbox 谓词恒排除 −1）。W 为 8 对齐，补齐后片段总长为 8 的倍数，下一核的 W 不变。
    // =======================================================================
    __aicore__ inline void FillRowSentinel(uint32_t v, uint32_t rBase, uint32_t rCnt)
    {
        for (uint32_t dr = 0; dr < rCnt; ++dr) {
            const uint32_t r = rBase + dr;
            const uint32_t cursor = static_cast<uint32_t>(CountAcc.GetValue(static_cast<int32_t>(dr)));
            const uint32_t padEnd = Ceil8(cursor);
            if (padEnd <= cursor) {
                continue;
            }
            const uint32_t padLen = padEnd - cursor;
            Duplicate(MaskTensor, static_cast<T>(-1.0f), static_cast<int32_t>(8));
            SetFlag<HardEvent::V_MTE3>(evVmte3_);
            WaitFlag<HardEvent::V_MTE3>(evVmte3_);
            for (uint32_t lane = 0; lane < 6; ++lane) {
                CopyBucketOut(BucketLaneBase(v, r, lane) + cursor, MaskTensor, padLen);
            }
            for (uint32_t lane = 0; lane < 4; ++lane) {
                CopyBucketOut(BucketLaneBase(v, r, SLOT_DEPTHS + lane) + cursor, MaskTensor, padLen);
            }
            CopyBucketOut(BucketLaneBase(v, r, SLOT_GIDX) + cursor, MaskTensor, padLen);
        }
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    // =======================================================================
    // A3SwitchViewOffsets — view 切换：等待上一批 bucket 写 MTE3 读毕，
    //   再复用 Dst2Tensor 分块读取本核写起点 W（及行总长 L）至 CountAcc 行窗
    //   （自 PhaseA3 拆出，纯代码搬移）
    // =======================================================================
    __aicore__ inline void A3SwitchViewOffsets(uint32_t v, uint32_t wBase, uint32_t rCnt)
    {
        const uint32_t offsetRowCap = (DST2_BUFFER_NUM * gaussNumPerLoop) / bucketOffsetRowStride_;
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        for (uint32_t sub = 0; sub < rCnt; sub += offsetRowCap) {
            const uint32_t subCnt = (rCnt - sub < offsetRowCap) ? (rCnt - sub) : offsetRowCap;
            SetFlag<HardEvent::V_MTE2>(evVmte2_);
            WaitFlag<HardEvent::V_MTE2>(evVmte2_);
            for (uint32_t k = 0; k < subCnt; ++k) {
                DataCopyParams cpOffset{1, static_cast<uint16_t>(bucketOffsetRowStride_ * FLOAT_SIZE), 0, 0};
                DataCopyPad(Dst2Tensor[k * bucketOffsetRowStride_],
                            gathermaskGM[bucketOffsetBase_ +
                                         (static_cast<uint64_t>(v) * Rq_ + wBase + sub + k) * bucketOffsetRowStride_],
                            cpOffset, DataCopyPadParams{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);
            for (uint32_t k = 0; k < subCnt; ++k) {
                const int32_t src = static_cast<int32_t>(k * bucketOffsetRowStride_);
                CountAcc.SetValue(static_cast<int32_t>(sub + k),
                                  Dst2Tensor.GetValue(src + static_cast<int32_t>(blockIndex)));
                // small-N：同时保存行总长 L（全局空行跳过用，免 A3 行 VF 开销）
                CountAcc.SetValue(static_cast<int32_t>(COUNT_ACC_ROW_CAP) + static_cast<int32_t>(sub + k),
                                  Dst2Tensor.GetValue(src + static_cast<int32_t>(bucketTotalLenIdx_)));
            }
        }
        lastA3View_ = v;
    }

    // =======================================================================
    // A3ScatterRow — 单行桶散射：行 mask 生成 → 压缩 12 路 → 写 bucket → cursor 前推
    //   （自 PhaseA3 拆出，纯代码搬移；v3：尾哨兵由 FillRowSentinel 统一补齐，空行跳过）
    // =======================================================================
    __aicore__ inline void A3ScatterRow(uint32_t v, uint32_t wBase, uint32_t dr, uint32_t loopIdx)
    {
        constexpr uint32_t vl = GetVecLen() / sizeof(T);
        const uint32_t r = wBase + dr;
        // small-N：全局空行跳过（L==0 → 本行无任何核的数据，
        // 跳过 mask/gidx/compress 全部 VF 调用——小 N 聚类数据的
        // 空行占比大，实测可省 30-40% A3 行循环开销）
        const uint32_t rowL = static_cast<uint32_t>(
            CountAcc.GetValue(static_cast<int32_t>(COUNT_ACC_ROW_CAP) + static_cast<int32_t>(dr)));
        if (rowL == 0) {
            return;
        }
        const float lo = static_cast<float>(r) * tileSize;
        const float hi = lo + tileSize;
        const uint16_t rep = static_cast<uint16_t>((curValidLen_ + vl - 1) / vl);
        // 行首同步：上一行 12 路桶写读毕（GL/Dst2/GatherIndex 方可覆写）
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        // 行谓词掩码物化（YFilterMaskVF 单流）
        asc_vf_call<FlashGaussianBuildMaskYFilterMaskVF<T>>(
            (__ubuf__ T *)MaskTensor.GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMIN_H].GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMAX_H].GetPhyAddr(), static_cast<T>(lo),
            static_cast<T>(hi), curValidLen_, rep);
        // gidx 首建 + 行谓词紧凑（Arange → GL_M0 → GatherIndexTensor；AR = 行命中数）
        const uint32_t hits = GaussIndexStage0(static_cast<int32_t>(loopIdx) * static_cast<int32_t>(gaussNumPerLoop));
        if (hits == 0) {
            return; // 本行本批无命中：无 V 写 → 无 MTE3 → 无需同步
        }
        // 11 路属性分两组压缩（6 路 → Computing，5 路 → Dst2）：每组内逐 lane
        // 独立 asc_vf_call（3510 单 VF 调用内逐 lane 复用 UnalignReg 不可靠）
        CompressLanes(InputTensor[taskNumPerCurLoop * IL_MX], 6, hits);
        CompressLanesTo(Dst2Tensor, InputTensor[taskNumPerCurLoop * IL_DEPTHS], 5, hits);
        // 12 路桶写（核内片段紧密打包：跨核 32B 行独占由 A2 的核级
        // Ceil8 前缀保证，核内 MTE3 有序无需对齐；尾哨兵在视图结束
        // 时每 (v,r) 核一次填充）
        SetFlag<HardEvent::V_MTE3>(evVmte3_);
        WaitFlag<HardEvent::V_MTE3>(evVmte3_);
        const uint32_t off = static_cast<uint32_t>(CountAcc.GetValue(static_cast<int32_t>(dr))); // float 精确
        for (uint32_t lane = 0; lane < 6; ++lane) {
            CopyBucketOut(BucketLaneBase(v, r, lane) + off, ComputingTensor[taskNumPerCurLoop * (GL_M0 + lane)], hits);
        }
        for (uint32_t lane = 0; lane < 5; ++lane) {
            CopyBucketOut(BucketLaneBase(v, r, SLOT_DEPTHS + lane) + off, Dst2Tensor[taskNumPerCurLoop * lane], hits);
        }
        CopyBucketOut(BucketLaneBase(v, r, SLOT_GIDX) + off, GatherIndexTensor, hits);
        CountAcc.SetValue(static_cast<int32_t>(dr), static_cast<T>(off + hits));
    }

    // =======================================================================
    // PhaseA3 — 按与 PhaseA1 相同的 batch 重扫，将 12 路属性压缩写入对应 tile 行 bucket
    //   调用阶段：Phase A 第 3 阶段（PhaseA2 同步完成后执行，重扫并将命中高斯压缩写入 tile 行 bucket，
    //             完成后经 SyncBarrier 进入 Phase B）。
    //   1. 切换 view 时，复用 Dst2Tensor 分块从 bucketOffset 载入本核在当前行窗的
    //      写入起始偏移 W（及行总长 L）到 CountAcc；
    //   2. 每批搬入输入并计算 GetRect 后，逐行生成行 mask → 压缩原始索引与 11 路数据
    //      → 写出 hits 个有效元素到 12 路 bucket slot（核内片段紧密排列，不逐批补 sentinel，
    //      尾哨兵在视图切换/行窗结束时由 FillRowSentinel 统一补齐），最后推进本核在 CountAcc 中的行写 cursor。
    // =======================================================================
    __aicore__ inline void PhaseA3()
    {
        BuildBatchPartition();
        // CountAcc buffer 容量固定为 COUNT_ACC_ROW_CAP (384) 行，按 tile 行窗口 [wBase, wBase+rCnt)
        // 分轮加载写起点并写入行 bucket
        for (uint32_t wBase = rowStart_; wBase < rowEnd_; wBase += COUNT_ACC_ROW_CAP) {
            const uint32_t rCnt = (rowEnd_ - wBase < COUNT_ACC_ROW_CAP) ? (rowEnd_ - wBase) : COUNT_ACC_ROW_CAP;
            // CountAcc[0..rCnt) 存放本核在当前 view 当前行窗各 tile 行 bucket 中的写入 cursor
            lastA3View_ = 0xFFFFFFFFu;
            for (uint64_t b = curBatchStart_; b < curBatchEnd_; ++b) {
                uint32_t v = 0;
                uint32_t loopIdx = 0;
                DecodeBatch(b, v, loopIdx);
                curBcIdx_ = v;
                cntGaussNum = ClampCnt(cntGM.GetValue(v));
                ComputingCurGaussNum(cntGaussNum);
                GetComputeLength(loopIdx);
                if (v != lastA3View_) {
                    if (lastA3View_ != 0xFFFFFFFFu) {
                        FillRowSentinel(lastA3View_, wBase, rCnt); // 旧视图核级尾哨兵
                    }
                    A3SwitchViewOffsets(v, wBase, rCnt);
                }
                CopyInViewPhase1(loopIdx);
                GetRect(loopIdx);
                CopyInViewPhase2(loopIdx);
                for (uint32_t dr = 0; dr < rCnt; ++dr) {
                    A3ScatterRow(v, wBase, dr, loopIdx);
                }
            }
            if (lastA3View_ != 0xFFFFFFFFu) {
                FillRowSentinel(lastA3View_, wBase, rCnt); // 旧视图核级尾哨兵
            }
        }
    }

    // =======================================================================
    // ProcessRowRun — 行段处理（本核同 (视图, 行) 的连续 tile 共享桶读取）
    //   L 读取与 bucket 批读每段每批各一次；
    //   per-tile 前缀驻留 preBuf（Dst2 lane1），tile_sum 由调用方按任务序记录
    // =======================================================================
    __aicore__ inline void ProcessRowRun(uint32_t bcIdx, uint32_t q, float ty, uint32_t startTIdx, uint32_t count,
                                         const LocalTensor<T> &txBuf, const LocalTensor<T> &preBuf)
    {
        // L 读取（每行段一次；MTE3 4B + 三同步对）
        {
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            SetFlag<HardEvent::V_MTE2>(evVmte2_);
            WaitFlag<HardEvent::V_MTE2>(evVmte2_);
            DataCopyParams cpL{1, static_cast<uint16_t>(FLOAT_SIZE), 0, 0};
            DataCopyPad(
                GatherIndexTensor,
                gathermaskGM[bucketOffsetBase_ + (static_cast<uint64_t>(bcIdx) * Rq_ + q) * bucketOffsetRowStride_ +
                             bucketTotalLenIdx_],
                cpL, DataCopyPadParams{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        }
        const uint32_t len = static_cast<uint32_t>(GatherIndexTensor.GetValue(0));
        for (uint32_t j = 0; j < count; ++j) {
            preBuf.SetValue(static_cast<int32_t>(j), ZERO_FLOAT_VALUE);
        }
        if (len == 0) {
            return; // 空行桶：整段 tile_sum = 0，零读零算
        }
        cntGaussNum = len;
        ComputingCurGaussNum(cntGaussNum);
        for (uint32_t li = 0; li < static_cast<uint32_t>(taskLoop); ++li) {
            GetComputeLength(li);
            CopyInFromBucket(bcIdx, q, li); // 3 段多 block 桶批读（每批一次）
            for (uint32_t j = 0; j < count; ++j) {
                if (j > 0) {
                    SetFlag<HardEvent::MTE3_V>(evMte3V_); // 等 tile j−1 输出写读毕（GL 可覆写）
                    WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                }
                const float txj = txBuf.GetValue(static_cast<int32_t>(j));
                const uint64_t segBase = (static_cast<uint64_t>(bcIdx) * numTile + startTIdx + j) * gaussNum;
                const uint32_t prefix = static_cast<uint32_t>(preBuf.GetValue(static_cast<int32_t>(j)));
                const uint32_t newPrefix = BoundFilterFused(li, txj, ty, segBase, prefix);
                preBuf.SetValue(static_cast<int32_t>(j), static_cast<T>(newPrefix));
            }
        }
    }

    __aicore__ inline void CopyInFromBucket(uint32_t bcIdx, uint32_t q, uint32_t taskLoopIndex)
    {
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_); // 等待上一批结果写回 MTE3 完成
        SetFlag<HardEvent::V_MTE2>(evVmte2_);
        WaitFlag<HardEvent::V_MTE2>(evVmte2_); // 等待上一批 Vector 写完 GatherIndexTensor / InputTensor

        const uint32_t batchOffset = taskLoopIndex * gaussNumPerLoop;
        const uint64_t base = BucketLaneBase(bcIdx, q, 0) + batchOffset;
        const uint32_t blockLen = curValidLen_ * static_cast<uint32_t>(sizeof(T));
        const uint32_t srcStride = static_cast<uint32_t>(laneStride_ - curValidLen_) * static_cast<uint32_t>(sizeof(T));
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyExtParams p1{6, blockLen, srcStride, 0, 0};
        DataCopyPad(InputTensor[taskNumPerCurLoop * IL_MX], gathermaskGM[base], p1, pad);
        DataCopyExtParams p2{5, blockLen, srcStride, 0, 0};
        DataCopyPad(InputTensor[taskNumPerCurLoop * IL_DEPTHS], gathermaskGM[base + SLOT_DEPTHS * laneStride_], p2,
                    pad);
        DataCopyExtParams p3{1, blockLen, srcStride, 0, 0};
        DataCopyPad(GatherIndexTensor, gathermaskGM[base + SLOT_GIDX * laneStride_], p3, pad);

        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_); // 等待 12 路搬入完成后进入 BoundFilterFused
    }

    // =======================================================================
    // FallbackTileFilter — 非对齐或 NaN tileGridY 下的直接扫描过滤
    //   调用阶段：Phase B 异常 fallback 路径（Process 遍历本核 tile 任务时，仅在 tileGridY 非
    //             tileSize 整数倍或为 NaN 时调用）。
    //   不经过 tile 行 bucket，直接分批扫描该 view 原始输入：
    //   GetRect → Y+bbox 联合粗过滤 → 压缩前 7 路属性与索引 → 精过滤 → 输出 gauss_index / tile_depths。
    // =======================================================================
    // =======================================================================
    // FallbackFineOutput — fallback 路径步骤 3/4：中心/椭圆精过滤 →
    //   压缩最终命中的 gauss_index 与 tile_depths → 写出 GM
    //   （自 FallbackTileFilter 拆出，纯代码搬移）
    // =======================================================================
    __aicore__ inline void FallbackFineOutput(uint32_t bcIdx, uint32_t boundHits, float tileGridX, float tileGridY)
    {
        constexpr uint32_t vlF32 = GetVecLen() / sizeof(float);
        // 3. 中心/椭圆精过滤
        const uint16_t repFine = static_cast<uint16_t>((boundHits + vlF32 - 1) / vlF32);
        asc_vf_call<FlashGaussianBuildMaskFineMaskVF<T>>(
            (__ubuf__ T *)MaskTensor.GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_M0].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_M1].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_OP].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C00].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C01].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C11].GetPhyAddr(), static_cast<T>(tileGridX),
            static_cast<T>(tileGridY), static_cast<T>(tileSize), boundHits, repFine);
        // 4. 压缩最终命中的 gauss_index 与 tile_depths 并写出到 GM
        asc_vf_call<FlashGaussianBuildMaskCompressVF<T>>((__ubuf__ T *)GatherIndexTensor.GetPhyAddr(),
                                                         (__ubuf__ T *)GatherIndexTensor.GetPhyAddr(),
                                                         (__ubuf__ T *)MaskTensor.GetPhyAddr(), boundHits, repFine);
        // 读取专用寄存器 SPR.AR 中 GatherMask 累计写出的字节数，除以 sizeof(T) 得到精过滤命中高斯数
        uint32_t fineHits = static_cast<uint32_t>(AscendC::Reg::GetSpr<AscendC::SpecialPurposeReg::AR>()) / sizeof(T);
        fineHitsStaging_ = fineHits;
        fineHits = fineHitsStaging_;
        asc_vf_call<FlashGaussianBuildMaskCompressVF<T>>(
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_M0].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_DEPTH].GetPhyAddr(),
            (__ubuf__ T *)MaskTensor.GetPhyAddr(), boundHits, repFine);
        const uint32_t copyLength = Ceil8(fineHits);
        const uint32_t tIdx = (taskStart_ + curTaskIdx_) % numTile;
        const uint64_t segBase = (static_cast<uint64_t>(bcIdx) * numTile + tIdx) * gaussNum;
        SetFlag<HardEvent::V_MTE3>(evVmte3_);
        WaitFlag<HardEvent::V_MTE3>(evVmte3_);
        CopyGmRowOut(gaussindexGM, segBase + gatherStartIndex, GatherIndexTensor, copyLength);
        CopyGmRowOut(tiledepthsGM, segBase + gatherStartIndex, ComputingTensor[taskNumPerCurLoop * GL_M0], copyLength);
        gatherStartIndex += fineHits;
    }

    __aicore__ inline void FallbackTileFilter(uint32_t bcIdx, float tileGridX, float tileGridY)
    {
        cntGaussNum = ClampCnt(cntGM.GetValue(bcIdx));
        ComputingCurGaussNum(cntGaussNum);
        constexpr uint32_t vlF32 = GetVecLen() / sizeof(float);
        for (uint32_t taskLoopIndex = 0; taskLoopIndex < static_cast<uint32_t>(taskLoop); ++taskLoopIndex) {
            GetComputeLength(taskLoopIndex);
            CopyInViewPhase1(taskLoopIndex);
            GetRect(taskLoopIndex);
            CopyInViewPhase2(taskLoopIndex);
            // 1. 联合粗过滤（Y 范围 + 2D bbox）
            const uint16_t repM = static_cast<uint16_t>((curValidLen_ + vlF32 - 1) / vlF32);
            asc_vf_call<FlashGaussianBuildMaskYBoundMaskVF<T>>(
                (__ubuf__ T *)MaskTensor.GetPhyAddr(),
                (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMIN_W].GetPhyAddr(),
                (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMIN_H].GetPhyAddr(),
                (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMAX_W].GetPhyAddr(),
                (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMAX_H].GetPhyAddr(), static_cast<T>(tileGridX),
                static_cast<T>(tileGridY), static_cast<T>(tileSize), curValidLen_, repM);
            // 2. 压缩原始索引与精过滤所需的 7 路属性（MX..DEPTHS → GL 0..6）
            const uint32_t boundHits =
                GaussIndexStage0(static_cast<int32_t>(taskLoopIndex) * static_cast<int32_t>(gaussNumPerLoop));
            if (boundHits == 0) {
                continue;
            }
            CompressLanes(InputTensor[taskNumPerCurLoop * IL_MX], 7, boundHits);
            FallbackFineOutput(bcIdx, boundHits, tileGridX, tileGridY);
        }
    }

    // =======================================================================
    // ComputingCurGaussNum — 计算 8 对齐尾填充量 tailNum 与总批数 taskLoop
    //   调用阶段：Phase A1 / Phase A3（单 view 分批扫描前）、Phase B 常规路径
    //             （BucketTileFilter 读取行 bucket 总长 L 后）与 Phase B fallback 路径
    //             （FallbackTileFilter 分批扫描前）。
    // =======================================================================
    __aicore__ inline void ComputingCurGaussNum(uint32_t totalGaussNum)
    {
        uint32_t alignedGaussNum = Ceil8(totalGaussNum); // 8 元素 = 32B 对齐
        tailNum = alignedGaussNum - totalGaussNum;       // 尾批补齐元素数
        taskLoop = static_cast<int32_t>((totalGaussNum + gaussNumPerLoop - 1) / gaussNumPerLoop);
    }

    // =======================================================================
    // GetComputeLength — 计算当前批的 8 对齐 UB lane stride 与真实有效长度
    //   调用阶段：Phase A1 / Phase A3（逐批处理首步）与 Phase B（BucketTileFilter /
    //             FallbackTileFilter 分批循环首步）。
    //   - taskNumPerCurLoop：当前批按 8 对齐后的 UB lane stride（32B 对齐）
    //   - curValidLen_     ：当前批真实有效高斯数（VF mask 自动排除超出部分的尾填充）
    // =======================================================================
    __aicore__ inline void GetComputeLength(uint32_t taskLoopIndex)
    {
        if (taskLoopIndex == static_cast<uint32_t>(taskLoop) - 1) {
            taskNumPerCurLoop = (cntGaussNum + tailNum) - taskLoopIndex * gaussNumPerLoop;
        } else {
            taskNumPerCurLoop = gaussNumPerLoop;
        }
        uint32_t valid = cntGaussNum - taskLoopIndex * gaussNumPerLoop;
        curValidLen_ = (valid < taskNumPerCurLoop) ? valid : taskNumPerCurLoop;
    }

    // =======================================================================
    // CopyInViewPhase1 — 搬入 GetRect 所需的前置输入（opacity、cov00/cov11、means2d）
    //   调用阶段：Phase A1（步骤 2 逐批扫描：GetRect 前）、Phase A3（步骤 2 逐批重扫：GetRect 前）
    //             与 Phase B fallback 路径（FallbackTileFilter 分批循环：GetRect 前）。
    //   先搬入 opacity 与 covars2d 对角元（cov00/cov11）并同步，使 GetRect 可立刻计算半径；
    //   随后异步发起 means2d (x, y) 搬运，与 GetRect 半径计算流水线重叠（在 GetRect 算 bbox 前等待）。
    // =======================================================================
    __aicore__ inline void CopyInViewPhase1(uint32_t taskLoopIndex)
    {
        uint64_t viewBase = static_cast<uint64_t>(curBcIdx_) * gaussNum;
        uint64_t taskCopyinIndex = taskLoopIndex * gaussNumPerLoop;
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_); // 等待上一批 MTE3 读完 ComputingTensor / GatherIndexTensor
        SetFlag<HardEvent::V_MTE2>(evVmte2_);
        WaitFlag<HardEvent::V_MTE2>(evVmte2_); // 等待上一批 Vector 用完 InputTensor

        // 搬入 opacity、cov00、cov11（cov01 不参与 bbox 计算）
        CopyGm2UbPad(opacityGM, viewBase + taskCopyinIndex, opacityEnd_, InputTensor[taskNumPerCurLoop * IL_OP],
                     taskNumPerCurLoop);
        CopyGm2UbPad(covars2dGM, viewBase * 3 + taskCopyinIndex, covars2dEnd_, InputTensor[taskNumPerCurLoop * IL_C00],
                     taskNumPerCurLoop);
        CopyGm2UbPad(covars2dGM, viewBase * 3 + 2 * gaussNum + taskCopyinIndex, covars2dEnd_,
                     InputTensor[taskNumPerCurLoop * IL_C01], taskNumPerCurLoop);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_); // opacity / cov00 / cov11 就绪，可进入 GetRect
        // 异步搬入 means2d.x / means2d.y，与 GetRect 半径 vector 计算重叠，在 GetRect 内等待完成
        CopyGm2UbPad(means2dGM, viewBase * 2 + taskCopyinIndex, means2dEnd_, InputTensor[taskNumPerCurLoop * IL_MX],
                     taskNumPerCurLoop);
        CopyGm2UbPad(means2dGM, viewBase * 2 + gaussNum + taskCopyinIndex, means2dEnd_,
                     InputTensor[taskNumPerCurLoop * IL_MY], taskNumPerCurLoop);
    }

    // =======================================================================
    // CopyInViewPhase2 — 在 GetRect 消费完 cov00/cov11 后，搬入 conics (c00/c01/c11) 与 depths
    //   调用阶段：Phase A3（步骤 2 逐批重扫：GetRect 后）与 Phase B fallback 路径
    //             （FallbackTileFilter 分批循环：GetRect 后）。
    //   复用 IL_C00 / IL_C01 slot 存放 conics c00 / c01，补齐全部 11 路属性 lane。
    // =======================================================================
    __aicore__ inline void CopyInViewPhase2(uint32_t taskLoopIndex)
    {
        uint64_t viewBase = static_cast<uint64_t>(curBcIdx_) * gaussNum;
        uint64_t taskCopyinIndex = taskLoopIndex * gaussNumPerLoop;
        SetFlag<HardEvent::V_MTE2>(evVmte2_);
        WaitFlag<HardEvent::V_MTE2>(evVmte2_); // 等待 GetRect 用完 IL_C00 / IL_C01 后再覆写

        CopyGm2UbPad(conicsGM, viewBase * 3 + taskCopyinIndex, conicsEnd_, InputTensor[taskNumPerCurLoop * IL_C00],
                     taskNumPerCurLoop);
        CopyGm2UbPad(conicsGM, viewBase * 3 + gaussNum + taskCopyinIndex, conicsEnd_,
                     InputTensor[taskNumPerCurLoop * IL_C01], taskNumPerCurLoop);
        CopyGm2UbPad(conicsGM, viewBase * 3 + 2 * gaussNum + taskCopyinIndex, conicsEnd_,
                     InputTensor[taskNumPerCurLoop * IL_C11], taskNumPerCurLoop);
        CopyGm2UbPad(depthsGM, viewBase + taskCopyinIndex, depthsEnd_, InputTensor[taskNumPerCurLoop * IL_DEPTHS],
                     taskNumPerCurLoop);

        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_); // 等待 conics / depths 搬入完成
    }

    // =======================================================================
    // GaussIndexStage0 — 生成本批原始高斯索引 [vecStartIndex, ...) 并按 MaskTensor 压缩至 GatherIndexTensor
    //   调用阶段：Phase A3（步骤 2：行 mask 生成后，生成并压缩本批命中该 tile 行的原始高斯索引）与
    //             Phase B fallback 路径（FallbackTileFilter 步骤 2：联合粗过滤 mask
    //             生成后，生成并压缩粗过滤命中的原始高斯索引）。
    //   返回命中元素个数。
    // =======================================================================
    __aicore__ inline uint32_t GaussIndexStage0(int32_t vecStartIndex)
    {
        if (curValidLen_ == 0) {
            return 0;
        }
        constexpr uint32_t vlIdx = GetVecLen() / sizeof(T);
        uint16_t repIdx = static_cast<uint16_t>((taskNumPerCurLoop + vlIdx - 1) / vlIdx);
        asc_vf_call<FlashGaussianBuildMaskArangeVF<T>>(
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_M0].GetPhyAddr(), vecStartIndex, taskNumPerCurLoop,
            repIdx);
        return CompressSingle(GatherIndexTensor, ComputingTensor[taskNumPerCurLoop * GL_M0]);
    }

    // =======================================================================
    // GetRect — 计算本批高斯的阈值 w2 与裁剪后的 2D 屏幕 bbox [rmin_w, rmax_w] × [rmin_h, rmax_h]
    //   调用阶段：Phase A1（步骤 2：CopyInViewPhase1 之后，无需 CopyInViewPhase2）、
    //             Phase A3（步骤 2：CopyInViewPhase1 与 CopyInViewPhase2 之间）及
    //             Phase B fallback 路径（FallbackTileFilter 分批循环：同 Phase A3）。
    //   1. 调用两次 RadiusHeadVF：计算 w2（暂存 GL_C00）及 X/Y 轴半径 sqrt(cov*w2)（GL_M1 / GL_C11）；
    //   2. 取整得到半宽 w = floor(sqrt(cov00*w2)+1) → IL_C00、半高 h = floor(sqrt(cov11*w2)+1) → IL_C01，
    //      并将 w2 写回 IL_OP 供后续椭圆精过滤使用；
    //   3. 等待 means2d（IL_MX / IL_MY）就绪，计算 clamp(m ± r, 0, size - 1) 写入 IL_RMIN_W..IL_RMAX_H。
    // =======================================================================
    __aicore__ inline void GetRect(uint32_t taskLoopIndex)
    {
        // 1. 计算 w2（GL_C00）以及 X/Y 轴半径 sqrt(cov00*w2)（GL_M1）、sqrt(cov11*w2)（GL_C11）
        constexpr uint32_t vlF32 = GetVecLen() / sizeof(float);
        uint16_t repeatTimes = static_cast<uint16_t>((taskNumPerCurLoop + vlF32 - 1) / vlF32);
        asc_vf_call<FlashGaussianBuildMaskRadiusHeadVF<T>>(
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C00].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_M1].GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_OP].GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_C00].GetPhyAddr(), bbox_mult2, taskNumPerCurLoop,
            repeatTimes);
        asc_vf_call<FlashGaussianBuildMaskRadiusHeadVF<T>>(
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C00].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C11].GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_OP].GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_C01].GetPhyAddr(), bbox_mult2, taskNumPerCurLoop,
            repeatTimes);

        // 2. 计算整像素半宽/半高 w、h 覆写到 IL_C00 / IL_C01，并将 w2 写回 IL_OP
        Adds(ComputingTensor[taskNumPerCurLoop * GL_M1], ComputingTensor[taskNumPerCurLoop * GL_M1], ONE_FLOAT_VALUE,
             taskNumPerCurLoop);
        Adds(ComputingTensor[taskNumPerCurLoop * GL_C11], ComputingTensor[taskNumPerCurLoop * GL_C11], ONE_FLOAT_VALUE,
             taskNumPerCurLoop);
        Floor(InputTensor[taskNumPerCurLoop * IL_C00], ComputingTensor[taskNumPerCurLoop * GL_M1], taskNumPerCurLoop);
        Floor(InputTensor[taskNumPerCurLoop * IL_C01], ComputingTensor[taskNumPerCurLoop * GL_C11], taskNumPerCurLoop);

        Adds(InputTensor[taskNumPerCurLoop * IL_OP], ComputingTensor[taskNumPerCurLoop * GL_C00], ZERO_FLOAT_VALUE,
             taskNumPerCurLoop);

        // 等待异步搬运的 means2d (IL_MX / IL_MY) 就绪
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);

        // 3. 计算 bbox rect = clamp(m ± w/h, 0, W-1 / H-1)
        //    先 ClampMin(0) 再 ClampMax(size-1)，保证非法输入（opacity <= 0 或负方差产生 NaN）
        //    被后续开区间重叠判定安全排除
        Sub(ComputingTensor[taskNumPerCurLoop * GL_M1], InputTensor[taskNumPerCurLoop * IL_MX],
            InputTensor[taskNumPerCurLoop * IL_C00], taskNumPerCurLoop);
        Sub(ComputingTensor[taskNumPerCurLoop * GL_C00], InputTensor[taskNumPerCurLoop * IL_MY],
            InputTensor[taskNumPerCurLoop * IL_C01], taskNumPerCurLoop);

        ClampMin(ComputingTensor[taskNumPerCurLoop * GL_C11], ComputingTensor[taskNumPerCurLoop * GL_M1],
                 ZERO_FLOAT_VALUE, taskNumPerCurLoop);
        ClampMin(ComputingTensor[taskNumPerCurLoop * GL_M0], ComputingTensor[taskNumPerCurLoop * GL_C00],
                 ZERO_FLOAT_VALUE, taskNumPerCurLoop);

        ClampMax(InputTensor[taskNumPerCurLoop * IL_RMIN_W], ComputingTensor[taskNumPerCurLoop * GL_C11],
                 imageWidth - ONE_FLOAT_VALUE, taskNumPerCurLoop);
        ClampMax(InputTensor[taskNumPerCurLoop * IL_RMIN_H], ComputingTensor[taskNumPerCurLoop * GL_M0],
                 imageHeight - ONE_FLOAT_VALUE, taskNumPerCurLoop);

        Add(InputTensor[taskNumPerCurLoop * IL_C00], InputTensor[taskNumPerCurLoop * IL_MX],
            InputTensor[taskNumPerCurLoop * IL_C00], taskNumPerCurLoop);
        Add(InputTensor[taskNumPerCurLoop * IL_C01], InputTensor[taskNumPerCurLoop * IL_MY],
            InputTensor[taskNumPerCurLoop * IL_C01], taskNumPerCurLoop);

        ClampMin(ComputingTensor[taskNumPerCurLoop * GL_M1], InputTensor[taskNumPerCurLoop * IL_C00], ZERO_FLOAT_VALUE,
                 taskNumPerCurLoop);
        ClampMin(ComputingTensor[taskNumPerCurLoop * GL_C00], InputTensor[taskNumPerCurLoop * IL_C01], ZERO_FLOAT_VALUE,
                 taskNumPerCurLoop);

        ClampMax(InputTensor[taskNumPerCurLoop * IL_RMAX_W], ComputingTensor[taskNumPerCurLoop * GL_M1],
                 imageWidth - ONE_FLOAT_VALUE, taskNumPerCurLoop);
        ClampMax(InputTensor[taskNumPerCurLoop * IL_RMAX_H], ComputingTensor[taskNumPerCurLoop * GL_C00],
                 imageHeight - ONE_FLOAT_VALUE, taskNumPerCurLoop);
    }

    // =======================================================================
    // BoundFilterFused — 在 UB 内融合执行 bbox 粗过滤 + 中心/椭圆精过滤 + 输出写出
    //   调用阶段：Phase B 常规路径（ProcessRowRun 分批循环中，在 CopyInFromBucket 搬入行 bucket
    //   候选数据后，对行段内每个 tile 各调用一次）。
    //   1. 2D bbox 粗过滤（BoundMaskVF）→ 压缩索引至 Dst2 lane 2，无命中则早退；
    //   2. 压缩精过滤所需的 7 路属性（InputTensor[0..6] → ComputingTensor[0..6]）；
    //   3. 中心/椭圆相交精过滤（FineMaskVF）→ 压缩最终命中的 gauss_index（Dst2 lane 3）与 tile_depths；
    //   4. 将 Ceil8(fineHits) 长度的前缀追加写入 GM 输出段 segBase + prefix，返回新前缀。
    //   行段版：输出段基址与跨批累计前缀由调用方显式传入（同批桶数据供段内多个 tile 共用）。
    // =======================================================================
    __aicore__ inline uint32_t BoundFilterFused(uint32_t taskLoopIndex, float tileGridX, float tileGridY,
                                                uint64_t segBase, uint32_t prefix)
    {
        // 第二级 · all_in 谓词 → 0/1 掩码物化（§5.3 S4 ← 公式 2)）
        constexpr uint32_t vlF32 = GetVecLen() / sizeof(float);
        uint16_t repBound = static_cast<uint16_t>((curValidLen_ + vlF32 - 1) / vlF32);
        asc_vf_call<FlashGaussianBuildMaskBoundMaskVF<T>>(
            (__ubuf__ T *)MaskTensor.GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMIN_W].GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMIN_H].GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMAX_W].GetPhyAddr(),
            (__ubuf__ T *)InputTensor[taskNumPerCurLoop * IL_RMAX_H].GetPhyAddr(), static_cast<T>(tileGridX),
            static_cast<T>(tileGridY), static_cast<T>(tileSize), curValidLen_, repBound);

        // 粗压缩索引 → Dst2 lane 2。InputTensor 中的桶数据（含 bbox 各路）需保持完整供
        // 同批后续 tile 使用，不能再像逐 tile 重读桶时那样复用 IL_RMIN_W 作临时区。
        uint32_t boundHits = CompressSingle(Dst2Tensor[2 * gaussNumPerLoop], GatherIndexTensor);
        boundHitsStaging_ = boundHits; // 立即落存（VF 边界一致性），后续消费点重读
        if (boundHits == 0) {
            return prefix; // 本批粗紧凑集为空：精过滤/输出零长（前缀不变）
        }

        // 数据 7 路粗紧凑（MX,MY,OP,C00,C01,C11,DEPTHS 连续 lane → GL 0–6 连续 lane）
        boundHits = boundHitsStaging_;
        CompressLanes(InputTensor[taskNumPerCurLoop * IL_MX], 7, boundHits);

        // 第三级 · 精过滤谓词（中心/椭圆，闭区间 GE + 椭圆判别链）→ 0/1 掩码物化
        uint16_t repFine = static_cast<uint16_t>((boundHits + vlF32 - 1) / vlF32);
        asc_vf_call<FlashGaussianBuildMaskFineMaskVF<T>>(
            (__ubuf__ T *)MaskTensor.GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_M0].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_M1].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_OP].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C00].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C01].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_C11].GetPhyAddr(), static_cast<T>(tileGridX),
            static_cast<T>(tileGridY), static_cast<T>(tileSize), boundHits, repFine);

        // 输出双路紧凑：gauss_index（Dst2 lane 2 → Dst2 lane 3）与
        // tile_depths（GL_DEPTH → GL_M0；depths 无放缩，NaN bitwise 保留）。
        // GatherIndexTensor 保持桶 gidx 只读，理由同上。
        constexpr uint32_t vlPair = GetVecLen() / sizeof(T);
        uint16_t repPair = static_cast<uint16_t>((boundHits + vlPair - 1) / vlPair);
        asc_vf_call<FlashGaussianBuildMaskCompressVF<T>>((__ubuf__ T *)Dst2Tensor[3 * gaussNumPerLoop].GetPhyAddr(),
                                                         (__ubuf__ T *)Dst2Tensor[2 * gaussNumPerLoop].GetPhyAddr(),
                                                         (__ubuf__ T *)MaskTensor.GetPhyAddr(), boundHits, repPair);
        uint32_t fineHits = static_cast<uint32_t>(AscendC::Reg::GetSpr<AscendC::SpecialPurposeReg::AR>()) / sizeof(T);
        fineHitsStaging_ = fineHits; // 立即落存（VF 边界一致性），后续消费点重读
        asc_vf_call<FlashGaussianBuildMaskCompressVF<T>>(
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_M0].GetPhyAddr(),
            (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * GL_DEPTH].GetPhyAddr(),
            (__ubuf__ T *)MaskTensor.GetPhyAddr(), boundHits, repPair);
        fineHits = fineHitsStaging_; // 重读（一致值）
        uint32_t copyLength = Ceil8(fineHits);

        SetFlag<HardEvent::V_MTE3>(evVmte3_);
        WaitFlag<HardEvent::V_MTE3>(evVmte3_);
        CopyGmRowOut(gaussindexGM, segBase + prefix, Dst2Tensor[3 * gaussNumPerLoop], copyLength);
        CopyGmRowOut(tiledepthsGM, segBase + prefix, ComputingTensor[taskNumPerCurLoop * GL_M0], copyLength);

        return prefix + fineHits;
    }

    // =======================================================================
    // CompressSingle — 按 MaskTensor 执行单 lane 有序压缩并返回命中元素数（SPR.AR / sizeof(T)）
    //   调用阶段：Phase A3 / Phase B fallback 路径（由 GaussIndexStage0 调用压缩原始高斯索引）与
    //             Phase B 常规路径（BoundFilterFused 步骤 1 粗压缩行 bucket 候选索引）。
    // =======================================================================
    __aicore__ inline uint32_t CompressSingle(const LocalTensor<T> &dst, const LocalTensor<T> &src)
    {
        if (curValidLen_ == 0) {
            return 0;
        }
        constexpr uint32_t vlCmp = GetVecLen() / sizeof(T);
        uint16_t repCmp = static_cast<uint16_t>((curValidLen_ + vlCmp - 1) / vlCmp);
        asc_vf_call<FlashGaussianBuildMaskCompressVF<T>>((__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ T *)src.GetPhyAddr(),
                                                         (__ubuf__ T *)MaskTensor.GetPhyAddr(), curValidLen_, repCmp);
        // 读取专用寄存器 SPR.AR 中 GatherMask 累计写出的字节数，除以 sizeof(T) 返回压缩后命中元素数
        return static_cast<uint32_t>(AscendC::Reg::GetSpr<AscendC::SpecialPurposeReg::AR>()) / sizeof(T);
    }

    // 显式 dst 多 lane 压缩（逐 lane 单流 CompressVF；与 CompressLanes 同构，
    //   仅 dst 基址可指定——A3 波 2 IL 6–10 → Dst2 0–4）
    __aicore__ inline void CompressLanesTo(const LocalTensor<T> &dstBase, const LocalTensor<T> &srcBase, uint16_t lanes,
                                           uint32_t hits)
    {
        if (curValidLen_ == 0 || hits == 0) {
            return;
        }
        constexpr uint32_t vlCmp = GetVecLen() / sizeof(T);
        uint16_t repCmp = static_cast<uint16_t>((curValidLen_ + vlCmp - 1) / vlCmp);
        for (uint16_t lane = 0; lane < lanes; ++lane) {
            asc_vf_call<FlashGaussianBuildMaskCompressVF<T>>(
                (__ubuf__ T *)dstBase[taskNumPerCurLoop * lane].GetPhyAddr(),
                (__ubuf__ T *)srcBase[taskNumPerCurLoop * lane].GetPhyAddr(), (__ubuf__ T *)MaskTensor.GetPhyAddr(),
                curValidLen_, repCmp);
        }
    }

    // =======================================================================
    // CompressLanes — 按 MaskTensor 依次压缩 srcBase 起的连续 lanes 路到 ComputingTensor[GL_M0..]
    //   调用阶段：Phase A3（步骤 2：压缩 11 路属性写入行 bucket）、Phase B 常规路径
    //             （BoundFilterFused 步骤 2：粗压缩精过滤所需的 7 路属性）与 Phase B fallback 路径
    //             （FallbackTileFilter 步骤 2：粗压缩精过滤所需的 7 路属性）。
    // =======================================================================
    __aicore__ inline void CompressLanes(const LocalTensor<T> &srcBase, uint16_t lanes, uint32_t hits)
    {
        if (curValidLen_ == 0 || hits == 0) {
            return;
        }
        constexpr uint32_t vlCmp = GetVecLen() / sizeof(T);
        uint16_t repCmp = static_cast<uint16_t>((curValidLen_ + vlCmp - 1) / vlCmp);
        for (uint16_t lane = 0; lane < lanes; ++lane) {
            asc_vf_call<FlashGaussianBuildMaskCompressVF<T>>(
                (__ubuf__ T *)ComputingTensor[taskNumPerCurLoop * (GL_M0 + lane)].GetPhyAddr(),
                (__ubuf__ T *)srcBase[taskNumPerCurLoop * lane].GetPhyAddr(), (__ubuf__ T *)MaskTensor.GetPhyAddr(),
                curValidLen_, repCmp);
        }
    }

    // =======================================================================
    // CopyGm2UbPad — 从 GM 单 lane 以 1B 粒度搬入 elemCount 个元素至 UB（自动裁剪至 tensor 末端 gmEnd）
    //   调用阶段：Phase A1 / Phase A3 与 Phase B fallback 路径（由 CopyInViewPhase1 / CopyInViewPhase2 调用，
    //             执行原始 view 输入 tensor GM → UB 搬入，避免非 32B 对齐或尾批 8 对齐越界）。
    // =======================================================================
    __aicore__ inline void CopyGm2UbPad(const GlobalTensor<T> &gm, uint64_t gmOffset, uint64_t gmEnd,
                                        const LocalTensor<T> &dst, uint32_t elemCount)
    {
        uint64_t readable = (gmEnd > gmOffset) ? (gmEnd - gmOffset) : 0;
        uint32_t readLen = (static_cast<uint64_t>(elemCount) <= readable) ? elemCount : static_cast<uint32_t>(readable);
        if (readLen == 0) {
            return;
        }
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams copyParams{1, static_cast<uint16_t>(readLen * sizeof(T)), 0, 0};
        DataCopyPad(dst, gm[gmOffset], copyParams, padParams);
    }

    // =======================================================================
    // CopyGmRowOut — 将 UB 精压缩结果追加写出到输出 tensor（gauss_index / tile_depths）当前 tile 段
    //   调用阶段：Phase B 常规路径（BoundFilterFused 步骤 4）与 Phase B fallback 路径
    //             （FallbackTileFilter 步骤 4）—— 1B 粒度写出并按段末边界自动裁剪，避免越界。
    // =======================================================================
    __aicore__ inline void CopyGmRowOut(GlobalTensor<T> &gm, uint64_t gmOffset, const LocalTensor<T> &src,
                                        uint32_t copyLength)
    {
        uint64_t gmEnd = gmOffset - gatherStartIndex + gaussNum; // 本 tile 输出段末端（segBase + gaussNum）
        uint64_t writable = (gmEnd > gmOffset) ? (gmEnd - gmOffset) : 0;
        uint32_t writeLen =
            (static_cast<uint64_t>(copyLength) <= writable) ? copyLength : static_cast<uint32_t>(writable);
        if (writeLen == 0) {
            return;
        }
        DataCopyParams copyParams{1, static_cast<uint16_t>(writeLen * FLOAT_SIZE), 0, 0};
        DataCopyPad(gm[gmOffset], src, copyParams);
    }

    // =======================================================================
    // CopyOutTileSum — tile_sum 分块批量写回（int32 计数直出；块内任务连续 →
    // GM 段连续；blockLen 不要求 32B 对齐，DataCopyPad 口径）
    // =======================================================================
    __aicore__ inline void CopyOutTileSum(uint32_t taskBase, uint32_t tileCnt)
    {
        SetFlag<HardEvent::V_MTE3>(evVmte3_);
        WaitFlag<HardEvent::V_MTE3>(evVmte3_);

        DataCopyParams dataCopyParams{1, static_cast<uint16_t>(tileCnt * sizeof(int32_t)), 0, 0};
        DataCopyPad(tilesumGM[taskBase], TileSumTensor, dataCopyParams);

        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

private:
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> InputTensorBuffer, MaskTensorBuffer;
    TBuf<TPosition::VECCALC> ComputingTensorBuffer, GatherIndexTensorBuffer, TileSumTensorBuffer;
    TBuf<TPosition::VECCALC> Dst2TensorBuffer, CountAccBuffer, BatchPrefixBuffer;
    LocalTensor<T> InputTensor, MaskTensor, ComputingTensor, GatherIndexTensor;
    LocalTensor<T> Dst2Tensor;
    LocalTensor<int32_t> TileSumTensor;
    LocalTensor<T> CountAcc;
    LocalTensor<int32_t> BatchPrefix;

    GlobalTensor<T> means2dGM;
    GlobalTensor<T> opacityGM;
    GlobalTensor<T> conicsGM;
    GlobalTensor<T> covars2dGM;
    GlobalTensor<T> depthsGM;
    GlobalTensor<int32_t> cntGM;
    GlobalTensor<T> tilegridGM;
    GlobalTensor<T> gathermaskGM;
    GlobalTensor<T> gaussindexGM;
    GlobalTensor<T> tiledepthsGM;
    GlobalTensor<int32_t> tilesumGM;

    uint64_t means2dEnd_ = 0; // 各输入张量元素总数（GM OOB 裁剪边界）
    uint64_t opacityEnd_ = 0;
    uint64_t conicsEnd_ = 0;
    uint64_t covars2dEnd_ = 0;
    uint64_t depthsEnd_ = 0;

    const FlashGaussianBuildMaskTilingData *td_;
    __ubuf__ T *bucketLenTable_ = nullptr; // 行桶 L 列 UB 缓存（Rebalance 内走表用）
    event_t evMte2V_;                      // MTE2 → V（CopyIn 后、Compute 前；Init 经 FetchEventID 赋值）
    event_t evVmte2_;                      // V → MTE2（Compute 读毕、下批 CopyIn 重写前，单缓冲复用）
    event_t evVmte3_;                      // V → MTE3（压缩 lane 写完、写 GM 前）
    event_t evMte3V_;                      // MTE3 → V（写 GM 读毕、下批 V 重写前）

    float imageWidth;
    float imageHeight;
    float tileSize;
    T bbox_mult2;         // FastGS紧凑盒预乘系数（= tiling 里的 2×bbox_mult；2.0 = 原行为）
    uint32_t taskStart_;  // 本核任务段基址（长核 blockIdx×taskNumPerLcore / 短核段式）
    uint32_t taskNum_;    // 本核任务段长（长短核差 ≤ 1）
    uint32_t curBcIdx_;   // 当前视图（UINT32_MAX 促使首任务触发视图切换）
    uint32_t curTaskIdx_; // 段内任务序（输出段 tIdx 解码用）
    uint32_t batchSize;
    uint32_t cameraNum;
    uint32_t numTile;
    uint32_t gaussNum;
    uint32_t gaussNumPerLoop;
    uint32_t cntGaussNum;       // 当前级紧凑集总长（批界）
    uint32_t curValidLen_;      // 本批有效长度（VF count；pad 区掩码排除）
    uint32_t tailNum;           // 尾批 pad 数（VF count 掩码排除区段长）
    int32_t taskLoop;           // 当前级批数
    uint32_t taskNumPerCurLoop; // 当前批 Ceil8 对齐 lane 长
    uint64_t blockIndex;
    volatile uint64_t gatherStartIndex; // 列表前缀偏移（VF 调用边界寄存器一致性防护：volatile 强制内存语义）
    volatile uint32_t boundHitsStaging_; // L2 批粗命中数落存/重读中转
    volatile uint32_t countStaging_;     // 行命中数落存/重读中转（AR 一致性防护）
    uint32_t Rq_ = 0;                    // 瓦片行桶数 ceil(H/ts)+1
    uint32_t blockDimWork = 1;           // 实际参与核数
    uint32_t bucketTotalLenIdx_ = 0; // offset 行内 L 列下标（= blockDim，与 host 行宽 align8(blockDim+1) 一致）
    uint32_t bucketOffsetRowStride_ = 8; // bucketOffset 每行元素数（align8(blockDim+1)，与 host 一致）
    uint64_t laneStride_ = 0;            // 桶 lane 步长 = Ceil8(N) + blockDim×8
    uint64_t BCR_ = 0;                   // (v,r) 段总数 B·C·Rq
    uint64_t coreRowCountBase_ = 0;      // coreRowCount 表基址（workspace 内）
    uint64_t coreRowCountStride_ = 0;    // coreRowCount 每核条带步长（8 元素对齐）
    uint64_t bucketOffsetBase_ = 0;      // bucketOffset 表基址
    uint64_t curBatchStart_ = 0;         // 本核批区间起
    uint64_t curBatchEnd_ = 0;           // 本核批区间止
    uint32_t taskG_ = 1;                 // 批数<核数时的行组分解：行组数（≥2 启用；1=原路径）
    uint32_t rowsPerGroup_ = 0;          // 每组行数
    uint64_t totalTasks_ = 0;            // 总任务数 = T×G（≤核数，每核 1 任务）
    uint32_t rowStart_ = 0;              // 本核行区间起（G=1 时 [0,Rq)）
    uint32_t rowEnd_ = 0;                // 本核行区间止
    uint32_t lastA3View_ = 0xFFFFFFFFu;
    volatile uint32_t fineHitsStaging_; // L2 批精命中数落存/重读中转
};
