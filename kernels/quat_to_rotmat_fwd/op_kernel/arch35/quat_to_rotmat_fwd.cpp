/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t QUAT_TAIL_DIM = 4;     // quat (B, 4, N): w, x, y, z
constexpr uint32_t ROTMAT_TAIL_DIM = 9;   // rotmat (B, 3, 3, N): R00, R01, R02, R10, ..., R22
constexpr uint32_t FLOAT_SIZE = 4;
constexpr uint32_t FLOAT_ALIGN_NUM = 8;   // 32 B / sizeof(float): DataCopyPad rightPadding granularity
constexpr uint32_t DB_NUM = 2;            // input + output double buffering
constexpr uint32_t LANE_NUM = 64;         // RegTensor<float> elements per data block (256 B)

constexpr float ZERO_FLOAT_VALUE = 0.0f;
constexpr float ONE_FLOAT_VALUE = 1.0f;
constexpr float TWO_FLOAT_VALUE = 2.0f;
constexpr float NORM_EPS_FLOAT = 1e-7f;   // degenerate threshold: norm_sq < 1e-7f (strict, FP32)

// Plane indices of the quat input buffer (w, x, y, z).
constexpr uint32_t QUAT_PLANE_W = 0;
constexpr uint32_t QUAT_PLANE_X = 1;
constexpr uint32_t QUAT_PLANE_Y = 2;
constexpr uint32_t QUAT_PLANE_Z = 3;

// Plane indices of the rotmat output buffer (R00..R22, row-major).
constexpr uint32_t ROTMAT_PLANE_R00 = 0;
constexpr uint32_t ROTMAT_PLANE_R01 = 1;
constexpr uint32_t ROTMAT_PLANE_R02 = 2;
constexpr uint32_t ROTMAT_PLANE_R10 = 3;
constexpr uint32_t ROTMAT_PLANE_R11 = 4;
constexpr uint32_t ROTMAT_PLANE_R12 = 5;
constexpr uint32_t ROTMAT_PLANE_R20 = 6;
constexpr uint32_t ROTMAT_PLANE_R21 = 7;
constexpr uint32_t ROTMAT_PLANE_R22 = 8;
}  // namespace

// quat_to_rotmat_fwd: per-sample quaternion -> 3x3 rotation matrix.
// Core math in __VEC_SCOPE__ + RegTensor (MicroAPI register-resident).
//
// Tiling: the (B, N) sample space is flattened at 64-lane block granularity into
// totalTaskNum = B * ceil(N / 64) blocks and split across cores (one "task" = one 64-lane block).
// Each core walks its contiguous block range in tiles of taskNumPerLoop samples (tBlocks blocks);
// a tile may span a batch boundary, in which case CopyIn / CopyOut issue one strided
// DataCopyPad (blockCount = channel count) per batch segment inside the tile. This removes the
// per-batch tail tiles of the previous N-only split.
//
// CopyIn / Compute / CopyOut shells are shared; the pipelines overlap as
// CopyIn(k+1) [MTE2] || Compute(k) [V] || CopyOut(k-1) [MTE3] with input and
// output double buffering.
class KernelQuatToRotmatFwd {
public:
    __aicore__ inline KernelQuatToRotmatFwd() {}

    __aicore__ inline void Init(GM_ADDR quat, GM_ADDR rotmat, const QuatToRotmatFwdTilingData* tilingData, TPipe* pipe)
    {
        ASSERT(GetBlockNum() != 0 && "Block Dim can not be Zero!");
        batchSizeNum = tilingData->batchSizeNum;
        gaussianNum = tilingData->gaussianNum;
        taskNumPerScore = tilingData->taskNumPerScore;
        taskNumPerLcore = tilingData->taskNumPerLcore;
        numLcore = tilingData->numLcore;
        taskNumPerLoop = static_cast<uint32_t>(tilingData->taskNumPerLoop);
        blocksPerBatch = (gaussianNum + LANE_NUM - 1) / LANE_NUM;
        tBlocks = taskNumPerLoop / LANE_NUM;

        // Task range of this core over the flattened block space [0, B * blocksPerBatch).
        blockIndex = GetBlockIdx();
        if (blockIndex < numLcore) {
            taskNumPerCore = taskNumPerLcore;
            taskStart = static_cast<uint32_t>(blockIndex) * taskNumPerLcore;
        } else {
            taskNumPerCore = taskNumPerScore;
            taskStart = numLcore * taskNumPerLcore + static_cast<uint32_t>(blockIndex - numLcore) * taskNumPerScore;
        }

        const uint64_t bnSize = static_cast<uint64_t>(batchSizeNum) * gaussianNum;
        quatGM.SetGlobalBuffer((__gm__ float*)quat, bnSize * QUAT_TAIL_DIM);
        rotmatGM.SetGlobalBuffer((__gm__ float*)rotmat, bnSize * ROTMAT_TAIL_DIM);

        // One plane = taskNumPerLoop floats (256 B aligned); buffers reserved by T, planes packed by
        // taskNumPerCurLoop inside each loop.
        const uint32_t planeSize = taskNumPerLoop * FLOAT_SIZE;
        pipe->InitBuffer(inBuffer, DB_NUM * QUAT_TAIL_DIM * planeSize);
        pipe->InitBuffer(outBuffer, DB_NUM * ROTMAT_TAIL_DIM * planeSize);
        inTensor = inBuffer.Get<float>();
        outTensor = outBuffer.Get<float>();
    }

    // Tiles are flattened into one linear iteration so the pipeline never drains between batches.
    __aicore__ inline void Process()
    {
        const uint32_t totalLoops = (taskNumPerCore + tBlocks - 1) / tBlocks;
        if (totalLoops == 0) {
            return;
        }
        CopyIn(0);
        for (uint32_t k = 0; k < totalLoops; k++) {
            if (k + 1 < totalLoops) {
                CopyIn(k + 1);  // MTE2: prefetch next tile
            }
            Compute(k);         // V: overlaps with the copies above / below
            if (k >= 1) {
                CopyOut(k - 1); // MTE3: write back the previous tile
            }
        }
        CopyOut(totalLoops - 1);
    }

private:
    // Per-tile parameters: flattened block start, block count of this tile, plane length (samples).
    __aicore__ inline void SetLoopParams(uint32_t k)
    {
        const uint32_t blockOff = k * tBlocks;
        curBlocks = taskNumPerCore - blockOff;
        if (curBlocks > tBlocks) {
            curBlocks = tBlocks;
        }
        taskNumPerCurLoop = curBlocks * LANE_NUM;  // multiple of 64
        blockStart = taskStart + blockOff;
    }

    // GM -> UB for one tile: one strided DataCopyPad per batch segment (blockCount = 4 quat planes).
    // Planes of a segment advance by planeStride in UB (dstStride is the gap in 32 B datablocks);
    // planes in GM are N floats apart (srcStride is the gap in bytes). A partial last block of a
    // batch is zero-filled up to the next 32 B boundary; lanes beyond that keep stale UB data but
    // every vector op is lane-independent and CopyOut writes exactly the real sample count.
    __aicore__ inline void CopyIn(uint32_t k)
    {
        SetLoopParams(k);
        const uint32_t parity = k % DB_NUM;
        LocalTensor<float> inCur = inTensor[parity * QUAT_TAIL_DIM * taskNumPerLoop];
        const uint32_t planeStride = taskNumPerCurLoop;

        if (k >= DB_NUM) {
            WaitFlag<HardEvent::V_MTE2>(parity);  // V has finished reading the same-parity input buffer
        }

        uint32_t done = 0;
        uint32_t batchIdx = blockStart / blocksPerBatch;
        uint32_t blockInBatch = blockStart % blocksPerBatch;
        while (done < curBlocks) {
            uint32_t segBlocks = curBlocks - done;
            const uint32_t batchRemainBlocks = blocksPerBatch - blockInBatch;
            if (segBlocks > batchRemainBlocks) {
                segBlocks = batchRemainBlocks;
            }
            const uint32_t n0 = blockInBatch * LANE_NUM;
            const uint32_t maxSamples = segBlocks * LANE_NUM;
            const uint32_t remainSamples = gaussianNum - n0;  // >= 1
            const uint32_t realSamples = (remainSamples < maxSamples) ? remainSamples : maxSamples;
            const uint32_t ubOff = done * LANE_NUM;
            const uint32_t alignSamples =
                ((realSamples + FLOAT_ALIGN_NUM - 1) / FLOAT_ALIGN_NUM) * FLOAT_ALIGN_NUM;
            const int64_t srcStride = static_cast<int64_t>(gaussianNum - realSamples) * FLOAT_SIZE;
            const int64_t dstStride = static_cast<int64_t>((planeStride - alignSamples) / FLOAT_ALIGN_NUM);
            const uint8_t rightPad =
                static_cast<uint8_t>((FLOAT_ALIGN_NUM - (realSamples % FLOAT_ALIGN_NUM)) % FLOAT_ALIGN_NUM);
            DataCopyExtParams copyParams{static_cast<uint16_t>(QUAT_TAIL_DIM), realSamples * FLOAT_SIZE,
                                         srcStride, dstStride, 0};
            DataCopyPadExtParams<float> padParams{rightPad != 0, 0, rightPad, ZERO_FLOAT_VALUE};
            const uint64_t gmBase = (static_cast<uint64_t>(batchIdx) * QUAT_TAIL_DIM) * gaussianNum + n0;
            DataCopyPad(inCur[ubOff], quatGM[gmBase], copyParams, padParams);

            done += segBlocks;
            ++batchIdx;
            blockInBatch = 0;
        }
        SetFlag<HardEvent::MTE2_V>(parity);
    }

    __aicore__ inline void Compute(uint32_t k)
    {
        SetLoopParams(k);
        const uint32_t parity = k % DB_NUM;
        WaitFlag<HardEvent::MTE2_V>(parity);
        LocalTensor<float> inCur = inTensor[parity * QUAT_TAIL_DIM * taskNumPerLoop];
        LocalTensor<float> outCur = outTensor[parity * ROTMAT_TAIL_DIM * taskNumPerLoop];
        if (k >= DB_NUM) {
            WaitFlag<HardEvent::MTE3_V>(parity);  // MTE3 has finished reading the same-parity output buffer
        }
        ComputeReg(inCur, outCur);
        SetFlag<HardEvent::V_MTE2>(parity);  // input buffer may be refilled
        SetFlag<HardEvent::V_MTE3>(parity);  // output buffer ready for write-back
    }

    // normalize + 9-element assembly, all in registers.
    // Instruction count per 64-lane block (ALU/select, excluding 4 loads + 9 stores): 38
    // (was 48). Key compressions: degenerate lanes zeroed by the ZEROING mask mode instead of
    // per-component Select + inv_s Select; q_hat scaled by 2 so the 9 products are already
    // 2*q_i*q_j and the 6 off-diagonal R entries need only Add/Sub; diagonals use 1 - (yy+zz).
    __aicore__ inline void ComputeReg(const LocalTensor<float>& inCur, const LocalTensor<float>& outCur)
    {
        __ubuf__ float* pIn = (__ubuf__ float*)inCur.GetPhyAddr();
        __ubuf__ float* pOut = (__ubuf__ float*)outCur.GetPhyAddr();
        const uint32_t stride = taskNumPerCurLoop;  // plane length of this loop (multiple of 64)
        const uint16_t laneBlocks = static_cast<uint16_t>(stride / LANE_NUM);

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::RegTensor<float> one;
            MicroAPI::Duplicate(one, ONE_FLOAT_VALUE, all);
            for (uint16_t blk = 0; blk < laneBlocks; ++blk) {
                const uint32_t off = static_cast<uint32_t>(blk) * LANE_NUM;

                MicroAPI::RegTensor<float> w, x, y, z;
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    w, pIn + QUAT_PLANE_W * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    x, pIn + QUAT_PLANE_X * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    y, pIn + QUAT_PLANE_Y * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    z, pIn + QUAT_PLANE_Z * stride + off, 1, all);

                // ---- safe normalize: norm_sq = w^2 + x^2 + y^2 + z^2 (FP32) ----
                MicroAPI::RegTensor<float> normSq, sqrtNs, invRaw;
                MicroAPI::Mul(normSq, w, w, all);
                MicroAPI::MulAddDst(normSq, x, x, all);
                MicroAPI::MulAddDst(normSq, y, y, all);
                MicroAPI::MulAddDst(normSq, z, z, all);
                // degenerate = norm_sq < 1e-7f (strict; NaN compares false -> normalized branch, IEEE propagation)
                MicroAPI::MaskReg degen, notDegen;
                MicroAPI::Compares<float, CMPMODE::LT>(degen, normSq, NORM_EPS_FLOAT, all);
                MicroAPI::Not(notDegen, degen, all);
                // inv_s = 1 / sqrt(norm_sq)   (Sqrt -> Div, no Rsqrt); degenerate lanes are masked out below
                MicroAPI::Sqrt(sqrtNs, normSq, all);
                MicroAPI::Div(invRaw, one, sqrtNs, all);

                // ---- q_hat: degenerate lanes -> (1, 0, 0, 0); otherwise q * inv_s ----
                // Mul with a notDegen mask zeroes the inactive (degenerate) lanes to +0.0; w is then
                // selected to 1.0 on degenerate lanes. NaN lanes are active (NaN < eps is false).
                MicroAPI::RegTensor<float> wh, xh, yh, zh;
                MicroAPI::Mul(xh, x, invRaw, notDegen);
                MicroAPI::Mul(yh, y, invRaw, notDegen);
                MicroAPI::Mul(zh, z, invRaw, notDegen);
                MicroAPI::Mul(wh, w, invRaw, notDegen);
                MicroAPI::Select(wh, one, wh, degen);

                // ---- scale q_hat by 2 so the 9 products are already 2*q_i*q_j ----
                MicroAPI::RegTensor<float> w2, x2, y2, z2;
                MicroAPI::Muls(w2, wh, TWO_FLOAT_VALUE, all);
                MicroAPI::Muls(x2, xh, TWO_FLOAT_VALUE, all);
                MicroAPI::Muls(y2, yh, TWO_FLOAT_VALUE, all);
                MicroAPI::Muls(z2, zh, TWO_FLOAT_VALUE, all);

                // ---- 9 products (scaled by 2): xx=2x^2, yy=2y^2, zz=2z^2, xy=2xy, xz=2xz, wy=2wy, wz=2wz, yz=2yz, xw=2xw ----
                MicroAPI::RegTensor<float> xx, yy, zz, xy, xz, wy, wz, yz, xw;
                MicroAPI::Mul(xx, x2, xh, all);
                MicroAPI::Mul(yy, y2, yh, all);
                MicroAPI::Mul(zz, z2, zh, all);
                MicroAPI::Mul(xy, x2, yh, all);
                MicroAPI::Mul(xz, x2, zh, all);
                MicroAPI::Mul(wy, w2, yh, all);
                MicroAPI::Mul(wz, w2, zh, all);
                MicroAPI::Mul(yz, y2, zh, all);
                MicroAPI::Mul(xw, x2, wh, all);

                // ---- 9 elements of R; a degenerate lane (q_hat = (1,0,0,0)) yields exactly the identity ----
                MicroAPI::RegTensor<float> r, t0;
                // R00 = 1 - 2(y^2 + z^2) = 1 - (yy + zz)
                MicroAPI::Add(t0, yy, zz, all);
                MicroAPI::Sub(r, one, t0, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R00 * stride + off, r, 1, all);
                // R01 = 2(xy - wz)
                MicroAPI::Sub(r, xy, wz, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R01 * stride + off, r, 1, all);
                // R02 = 2(xz + wy)
                MicroAPI::Add(r, xz, wy, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R02 * stride + off, r, 1, all);
                // R10 = 2(xy + wz)
                MicroAPI::Add(r, xy, wz, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R10 * stride + off, r, 1, all);
                // R11 = 1 - 2(x^2 + z^2) = 1 - (xx + zz)
                MicroAPI::Add(t0, xx, zz, all);
                MicroAPI::Sub(r, one, t0, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R11 * stride + off, r, 1, all);
                // R12 = 2(yz - xw)
                MicroAPI::Sub(r, yz, xw, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R12 * stride + off, r, 1, all);
                // R20 = 2(xz - wy)
                MicroAPI::Sub(r, xz, wy, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R20 * stride + off, r, 1, all);
                // R21 = 2(yz + xw)
                MicroAPI::Add(r, yz, xw, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R21 * stride + off, r, 1, all);
                // R22 = 1 - 2(x^2 + y^2) = 1 - (xx + yy)
                MicroAPI::Add(t0, xx, yy, all);
                MicroAPI::Sub(r, one, t0, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + ROTMAT_PLANE_R22 * stride + off, r, 1, all);
            }
        }
    }

    // UB -> GM for one tile: one strided DataCopyPad per batch segment (blockCount = 9 rotmat planes),
    // writing exactly realSamples elements per plane (padded lanes never reach GM).
    __aicore__ inline void CopyOut(uint32_t k)
    {
        SetLoopParams(k);
        const uint32_t parity = k % DB_NUM;
        LocalTensor<float> outCur = outTensor[parity * ROTMAT_TAIL_DIM * taskNumPerLoop];
        const uint32_t planeStride = taskNumPerCurLoop;

        WaitFlag<HardEvent::V_MTE3>(parity);

        uint32_t done = 0;
        uint32_t batchIdx = blockStart / blocksPerBatch;
        uint32_t blockInBatch = blockStart % blocksPerBatch;
        while (done < curBlocks) {
            uint32_t segBlocks = curBlocks - done;
            const uint32_t batchRemainBlocks = blocksPerBatch - blockInBatch;
            if (segBlocks > batchRemainBlocks) {
                segBlocks = batchRemainBlocks;
            }
            const uint32_t n0 = blockInBatch * LANE_NUM;
            const uint32_t maxSamples = segBlocks * LANE_NUM;
            const uint32_t remainSamples = gaussianNum - n0;  // >= 1
            const uint32_t realSamples = (remainSamples < maxSamples) ? remainSamples : maxSamples;
            const uint32_t ubOff = done * LANE_NUM;
            const uint32_t alignSamples =
                ((realSamples + FLOAT_ALIGN_NUM - 1) / FLOAT_ALIGN_NUM) * FLOAT_ALIGN_NUM;
            const int64_t srcStride = static_cast<int64_t>((planeStride - alignSamples) / FLOAT_ALIGN_NUM);
            const int64_t dstStride = static_cast<int64_t>(gaussianNum - realSamples) * FLOAT_SIZE;
            DataCopyExtParams copyParams{static_cast<uint16_t>(ROTMAT_TAIL_DIM), realSamples * FLOAT_SIZE,
                                         srcStride, dstStride, 0};
            const uint64_t gmBase = (static_cast<uint64_t>(batchIdx) * ROTMAT_TAIL_DIM) * gaussianNum + n0;
            DataCopyPad(rotmatGM[gmBase], outCur[ubOff], copyParams);

            done += segBlocks;
            ++batchIdx;
            blockInBatch = 0;
        }
        SetFlag<HardEvent::MTE3_V>(parity);
    }

private:
    TBuf<TPosition::VECCALC> inBuffer, outBuffer;
    LocalTensor<float> inTensor, outTensor;

    GlobalTensor<float> quatGM;
    GlobalTensor<float> rotmatGM;

    uint32_t batchSizeNum, gaussianNum, taskNumPerScore, taskNumPerLcore;
    uint32_t numLcore, taskNumPerLoop;
    uint32_t blocksPerBatch, tBlocks;
    uint32_t taskNumPerCore, taskStart;
    uint32_t curBlocks, blockStart, taskNumPerCurLoop;
    uint64_t blockIndex;
};

extern "C" __global__ __aicore__ void quat_to_rotmat_fwd(GM_ADDR quat, GM_ADDR rotmat, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(1)) {
        KernelQuatToRotmatFwd op;
        op.Init(quat, rotmat, &tilingData, &pipe);
        op.Process();
    }
}
