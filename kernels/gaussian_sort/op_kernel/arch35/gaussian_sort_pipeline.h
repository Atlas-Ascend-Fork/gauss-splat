/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gaussian_sort_pipeline.h
 * \brief GaussianSort 片上双缓冲排序流水
 */

#ifndef GAUSSIAN_SORT_PIPELINE_H
#define GAUSSIAN_SORT_PIPELINE_H

#include "gaussian_sort_common.h"
#include "kernel_operator.h"

namespace GaussianSortKernel {
using namespace AscendC;
using GaussianSortCommon::Ceil;
using GaussianSortCommon::KVFACTOR;
using GaussianSortCommon::ONE_REPEAT_SORT_NUM;

constexpr uint32_t SORT_LANES = GetVecLen() / sizeof(float);
constexpr uint32_t GROUPS_PER_VECTOR = SORT_LANES / ONE_REPEAT_SORT_NUM;
constexpr uint16_t TILE_COPY_BLOCKS = 1;  // 每个 tile 的单个字段在 GM 中连续存放。
constexpr uint32_t INPUT_SLOTS = 2;
constexpr uint32_t PING_SLOT = 0;
constexpr uint32_t PONG_SLOT = 1;
constexpr uint32_t MERGE_WAYS = 4;
constexpr uint16_t TWO_RUN_MASK = 0b0011;
constexpr uint16_t THREE_RUN_MASK = 0b0111;
constexpr uint16_t FOUR_RUN_MASK = 0b1111;

constexpr Reg::CastTrait SORT_ID_CAST = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

// Sort32 按降序排列，取负后得到原深度升序。尾部无效位置填负无穷，排在有效记录之后。
__simd_vf__ inline void PrepareDepths(__ubuf__ float* keys, uint32_t count, uint16_t repeats)
{
    Reg::RegTensor<float> depth, padding;
    Reg::MaskReg full = Reg::CreateMask<float>();
    Reg::Duplicate(padding, -__builtin_inff());
    for (uint16_t i = 0; i < repeats; ++i) {
        Reg::MaskReg valid = Reg::UpdateMask<float>(count);
        Reg::LoadAlign(depth, keys + i * SORT_LANES);
        Reg::Muls(depth, depth, -1.0f, valid);
        Reg::Select(depth, depth, padding, valid);
        Reg::StoreAlign(keys + i * SORT_LANES, depth, full);
    }
}

// 从交错的深度和 ID 中分离出 ID，仅将有效 ID 向零截断并写回输入槽。
__simd_vf__ inline void ExtractSortedIds(__ubuf__ int32_t* ids, __ubuf__ float* pairs, uint32_t count,
                                        uint16_t repeats)
{
    Reg::RegTensor<float> depth, value;
    Reg::RegTensor<int32_t> index;
    for (uint16_t i = 0; i < repeats; ++i) {
        Reg::MaskReg valid = Reg::UpdateMask<int32_t>(count);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(depth, value, pairs + KVFACTOR * i * SORT_LANES);
        Reg::Cast<int32_t, float, SORT_ID_CAST>(index, value, valid);
        Reg::StoreAlign(ids + i * SORT_LANES, index, valid);
    }
}

class GaussianSortPipeline {
public:
    // 绑定 GM 输入输出，并按最大 tile 的对齐长度划分本核的 UB。
    __aicore__ inline void Init(GM_ADDR schedule, GM_ADDR counts, GM_ADDR depths, GM_ADDR ids, GM_ADDR offsets,
                                GM_ADDR output, const GaussianSortTilingData& t)
    {
        // 每个视图的调度表依次存放各核任务结束位置、tile 编号和各 tile 的输出结束位置。
        coreOffsetsGM_.SetGlobalBuffer((__gm__ int64_t*)schedule);
        scheduleGM_ = coreOffsetsGM_[GetBlockNum()];
        tileOffsetsGM_ = scheduleGM_[t.tileNum];
        tileCntGaussGM_.SetGlobalBuffer((__gm__ int32_t*)counts);
        depthsGM_.SetGlobalBuffer((__gm__ float*)depths);
        gsIdsGM_.SetGlobalBuffer((__gm__ float*)ids);
        sortedOffsetGM_.SetGlobalBuffer((__gm__ int64_t*)offsets);
        sortedGsIdsGM_.SetGlobalBuffer((__gm__ int32_t*)output);

        // UB 共占 8N 个 32 位元素：[深度 N | ID N] × 两槽 + pairs_ 2N + scratch_ 2N。
        // 其中N 为最大 tile 按整向量向上对齐后的容量。
        // 与TilingKey=2原始路径相比，本UB策略对输入ID和输出ID进行了复用，因为在输出排序后的ID时，其输入ID已经不需要了。
        const uint32_t capacity = Ceil(t.maxMaskNum, SORT_LANES) * SORT_LANES;
        constexpr uint32_t ID_OFFSET = 1;  // 每个输入槽中，ID 紧随深度存放，偏移以 N 为单位。
        constexpr uint32_t PAIRS_OFFSET = INPUT_SLOTS * KVFACTOR;
        constexpr uint32_t SCRATCH_OFFSET = PAIRS_OFFSET + KVFACTOR;
        constexpr uint32_t UB_TENSOR_COUNT = SCRATCH_OFFSET + KVFACTOR;
        pipe_.InitBuffer(sortTmpBuf_, UB_TENSOR_COUNT * capacity * sizeof(float));
        auto base = sortTmpBuf_.Get<float>();
        for (uint32_t slot = 0; slot < INPUT_SLOTS; ++slot) {
            keys_[slot] = base[KVFACTOR * slot * capacity];
            ids_[slot] = base[(KVFACTOR * slot + ID_OFFSET) * capacity];
        }
        pairs_ = base[PAIRS_OFFSET * capacity];
        scratch_ = base[SCRATCH_OFFSET * capacity];
    }

    // 每个视图独立调度，逐 tile 发射搬入、计算和搬出。
    __aicore__ inline void LoopProcess(const GaussianSortTilingData& t, uint32_t blockIndex)
    {
        for (uint32_t view = 0; view < t.batchSize * t.cameraNum; ++view) {
            uint32_t queued = 0;
            // 从前缀和取得当前视图的输出起点及本核的任务区间 [begin, end)。
            const uint64_t meta = uint64_t(view) * t.scheduleNum;
            const uint64_t row = uint64_t(view) * t.tileNum;
            const uint64_t out = view ? sortedOffsetGM_.GetValue(view - 1) : 0;
            const int64_t begin = blockIndex ? coreOffsetsGM_.GetValue(meta + blockIndex - 1) : 0;
            const int64_t end = coreOffsetsGM_.GetValue(meta + blockIndex);
            for (int64_t j = begin; j < end; ++j) {
                const int64_t tile = scheduleGM_.GetValue(meta + j);
                const uint32_t count = tileCntGaussGM_.GetValue(row + tile);
                if (count == 0) {
                    continue;
                }
                const uint64_t offset = tile ? tileOffsetsGM_.GetValue(meta + tile - 1) : 0;

                // 输入 ID 和输出共用同一槽，复用前须等待上一次写回完成。
                const uint32_t slot = queued % INPUT_SLOTS;
                if (queued >= INPUT_SLOTS) {
                    WaitFlag<HardEvent::MTE3_MTE2>(slot);
                }
                Tile task{(row + tile) * t.gaussNum, out + offset, count};
                CopyIn(task, slot);
                auto sortedIds = Process(task, slot);
                CopyOut(task, slot, sortedIds);
                ++queued;
            }
            if (queued > 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(PING_SLOT);
                if (queued >= INPUT_SLOTS) {
                    WaitFlag<HardEvent::MTE3_MTE2>(PONG_SLOT);
                }
            }
        }
    }

private:
    struct Tile {
        uint64_t input;
        uint64_t output;
        uint32_t count;
    };

    // 搬入当前 tile 的有效深度和 ID，尾部填充由 PrepareDepths 在寄存器内完成。
    __aicore__ inline void CopyIn(const Tile& tile, uint32_t slot)
    {
        DataCopyExtParams copy;
        copy.blockCount = TILE_COPY_BLOCKS;
        copy.blockLen = tile.count * sizeof(float);
        DataCopyPad(keys_[slot], depthsGM_[tile.input], copy, DataCopyPadExtParams<float>{});
        DataCopyPad(ids_[slot], gsIdsGM_[tile.input], copy, DataCopyPadExtParams<float>{});
        SetFlag<HardEvent::MTE2_V>(slot);
    }

    // 将两到四段有序键值对合并为一段。每组中只有最后一段可能不足 width 条。
    __aicore__ inline void MergeFour(LocalTensor<float> dst, LocalTensor<float> src, uint32_t width, uint32_t n,
                                     uint16_t repeats = 1)
    {
        // 各段长度按记录数计算，源地址则按键值对占用的元素数偏移。
        constexpr uint32_t THIRD_RUN_INDEX = 2;
        constexpr uint32_t FOURTH_RUN_INDEX = 3;
        const uint32_t second = n - width;
        const uint32_t third = n > THIRD_RUN_INDEX * width ? n - THIRD_RUN_INDEX * width : 0;
        const uint32_t fourth = n > FOURTH_RUN_INDEX * width ? n - FOURTH_RUN_INDEX * width : 0;
        uint16_t lengths[MERGE_WAYS] = {uint16_t(width), uint16_t(second < width ? second : width),
                                        uint16_t(third < width ? third : width), uint16_t(fourth)};

        // 缺失的输入段复用合法首地址作为占位，由掩码排除。
        const uint16_t valid = fourth ? FOUR_RUN_MASK : (third ? THREE_RUN_MASK : TWO_RUN_MASK);
        MrgSortSrcList list(src, src[KVFACTOR * width],
                            third ? src[KVFACTOR * THIRD_RUN_INDEX * width] : src,
                            fourth ? src[KVFACTOR * FOURTH_RUN_INDEX * width] : src);
        uint32_t used[MERGE_WAYS];
        MrgSort<float, false>(dst, list, lengths, used, valid, repeats);
    }

    // 在 UB 内按深度排序，将最终的整型 ID 放回当前槽供 CopyOut 使用。
    __aicore__ inline LocalTensor<int32_t> Process(const Tile& tile, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto keys = keys_[slot];
        auto ids = ids_[slot];
        auto src = pairs_;
        auto dst = scratch_;

        // Sort32 按排序组执行，寄存器操作按整向量执行，末尾不足一向量时用掩码处理。
        const uint32_t groups = Ceil(tile.count, ONE_REPEAT_SORT_NUM);
        const uint32_t n = groups * ONE_REPEAT_SORT_NUM;
        const uint16_t repeats = Ceil(groups, GROUPS_PER_VECTOR);
        PrepareDepths((__ubuf__ float*)keys.GetPhyAddr(), tile.count, repeats);

        // 排序时只随键搬动 ID 的原始位，归并结束后再做数值转换。
        Sort32(src, keys, ids.ReinterpretCast<uint32_t>(), groups);
        for (uint32_t width = ONE_REPEAT_SORT_NUM; width < n; width *= MERGE_WAYS) {
            // 完整的四路分组可由一条 MrgSort 指令重复执行。
            const uint32_t groupSize = MERGE_WAYS * width;
            const uint32_t whole = n / groupSize;
            const uint32_t tail = n % groupSize;
            if (whole) {
                MergeFour(dst, src, width, groupSize, whole);
            }

            // 尾组含多段时单独归并，只剩一段时直接复制到本轮输出。
            const uint32_t offset = KVFACTOR * (n - tail);
            if (tail > width) {
                MergeFour(dst[offset], src[offset], width, tail);
            } else if (tail) {
                DataCopy(dst[offset], src[offset], KVFACTOR * tail);
            }

            // 交换归并缓冲区，下一轮直接读取本轮结果。
            auto tmp = src;
            src = dst;
            dst = tmp;
        }

        // 无论归并轮数为奇数还是偶数，src 都指向最终的有序键值对。
        ExtractSortedIds((__ubuf__ int32_t*)ids.GetPhyAddr(), (__ubuf__ float*)src.GetPhyAddr(), tile.count, repeats);
        SetFlag<HardEvent::V_MTE3>(slot);
        return ids.ReinterpretCast<int32_t>();
    }

    // 等待 ID 转换完成，仅写回有效记录。写回结束后通知搬入流水可以复用该槽。
    __aicore__ inline void CopyOut(const Tile& tile, uint32_t slot, LocalTensor<int32_t> sortedIds)
    {
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopyExtParams copy;
        copy.blockCount = TILE_COPY_BLOCKS;
        copy.blockLen = tile.count * sizeof(int32_t);
        DataCopyPad(sortedGsIdsGM_[tile.output], sortedIds, copy);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> sortTmpBuf_;
    LocalTensor<float> keys_[INPUT_SLOTS], ids_[INPUT_SLOTS], pairs_, scratch_;
    GlobalTensor<int64_t> coreOffsetsGM_, scheduleGM_, tileOffsetsGM_, sortedOffsetGM_;
    GlobalTensor<int32_t> tileCntGaussGM_, sortedGsIdsGM_;
    GlobalTensor<float> depthsGM_, gsIdsGM_;
};

}  // namespace GaussianSortKernel

#endif  // GAUSSIAN_SORT_PIPELINE_H
