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
constexpr uint32_t V_ROTMAT_TAIL_DIM = 9; // v_rotmat (B, 3, 3, N): G00, G01, G02, G10, ..., G22
constexpr uint32_t IN_TAIL_DIM = QUAT_TAIL_DIM + V_ROTMAT_TAIL_DIM;  // 13 input planes
constexpr uint32_t FLOAT_SIZE = 4;
constexpr uint32_t FLOAT_ALIGN_NUM = 8;   // 32 B / sizeof(float): DataCopyPad rightPadding granularity
constexpr uint32_t DB_NUM = 2;            // input + output double buffering
constexpr uint32_t LANE_NUM = 64;         // RegTensor<float> elements per data block (256 B)

constexpr float ZERO_FLOAT_VALUE = 0.0f;
constexpr float ONE_FLOAT_VALUE = 1.0f;
constexpr float TWO_FLOAT_VALUE = 2.0f;
constexpr float ROTMAT_COEFF = -2.0f;    // diagonal coefficient before the outer x2 (-> spec's -4)
constexpr float NORM_EPS_FLOAT = 1e-7f;  // degenerate threshold: norm_sq < 1e-7f (strict, FP32)

// Input plane indices: quat (w, x, y, z) followed by upstream gradient G00..G22.
constexpr uint32_t QUAT_PLANE_W = 0;
constexpr uint32_t QUAT_PLANE_X = 1;
constexpr uint32_t QUAT_PLANE_Y = 2;
constexpr uint32_t QUAT_PLANE_Z = 3;
constexpr uint32_t GRAD_PLANE_G00 = QUAT_TAIL_DIM + 0;
constexpr uint32_t GRAD_PLANE_G01 = QUAT_TAIL_DIM + 1;
constexpr uint32_t GRAD_PLANE_G02 = QUAT_TAIL_DIM + 2;
constexpr uint32_t GRAD_PLANE_G10 = QUAT_TAIL_DIM + 3;
constexpr uint32_t GRAD_PLANE_G11 = QUAT_TAIL_DIM + 4;
constexpr uint32_t GRAD_PLANE_G12 = QUAT_TAIL_DIM + 5;
constexpr uint32_t GRAD_PLANE_G20 = QUAT_TAIL_DIM + 6;
constexpr uint32_t GRAD_PLANE_G21 = QUAT_TAIL_DIM + 7;
constexpr uint32_t GRAD_PLANE_G22 = QUAT_TAIL_DIM + 8;

// Output plane indices: v_quat (vw, vx, vy, vz).
constexpr uint32_t VQUAT_PLANE_VW = 0;
constexpr uint32_t VQUAT_PLANE_VX = 1;
constexpr uint32_t VQUAT_PLANE_VY = 2;
constexpr uint32_t VQUAT_PLANE_VZ = 3;
}  // namespace

// quat_to_rotmat_bwd: VJP of quat_to_rotmat_fwd.
//   normalize q -> q_hat (same as fwd), g = dL/dq_hat from the 9 upstream-gradient planes,
//   dot = g . q_hat, v_k = (g_k - q_hat_k * dot) * inv_s, degenerate lanes forced to +0.0.
// Core math in __VEC_SCOPE__ + RegTensor (MicroAPI register-resident).
//
// Tiling: flattened 64-lane blocks over B * ceil(N / 64) split across cores (same as fwd); a tile
// may span a batch boundary, handled by one strided DataCopyPad per input tensor per batch segment.
// CopyIn / Compute / CopyOut shells are shared; the pipelines overlap as
// CopyIn(k+1) [MTE2] || Compute(k) [V] || CopyOut(k-1) [MTE3] with input and
// output double buffering.
class KernelQuatToRotmatBwd {
public:
    __aicore__ inline KernelQuatToRotmatBwd() {}

    __aicore__ inline void Init(GM_ADDR quat, GM_ADDR vRotmat, GM_ADDR vQuat, const QuatToRotmatBwdTilingData* tilingData,
                                TPipe* pipe)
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
        vRotmatGM.SetGlobalBuffer((__gm__ float*)vRotmat, bnSize * V_ROTMAT_TAIL_DIM);
        vQuatGM.SetGlobalBuffer((__gm__ float*)vQuat, bnSize * QUAT_TAIL_DIM);

        // One plane = taskNumPerLoop floats (256 B aligned); buffers reserved by T, planes packed by
        // taskNumPerCurLoop inside each loop.
        const uint32_t planeSize = taskNumPerLoop * FLOAT_SIZE;
        pipe->InitBuffer(inBuffer, DB_NUM * IN_TAIL_DIM * planeSize);
        pipe->InitBuffer(outBuffer, DB_NUM * QUAT_TAIL_DIM * planeSize);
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

    // GM -> UB for one tile: per batch segment one strided DataCopyPad for quat (4 planes) and one
    // for v_rotmat (9 planes). Planes of a segment advance by planeStride in UB (dstStride gap in
    // 32 B datablocks); GM planes are N floats apart (srcStride gap in bytes).
    __aicore__ inline void CopyIn(uint32_t k)
    {
        SetLoopParams(k);
        const uint32_t parity = k % DB_NUM;
        LocalTensor<float> inCur = inTensor[parity * IN_TAIL_DIM * taskNumPerLoop];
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
            const uint64_t quatBase = (static_cast<uint64_t>(batchIdx) * QUAT_TAIL_DIM) * gaussianNum + n0;
            DataCopyPad(inCur[ubOff], quatGM[quatBase], copyParams, padParams);

            DataCopyExtParams vCopyParams{static_cast<uint16_t>(V_ROTMAT_TAIL_DIM), realSamples * FLOAT_SIZE,
                                          srcStride, dstStride, 0};
            const uint64_t vRotmatBase = (static_cast<uint64_t>(batchIdx) * V_ROTMAT_TAIL_DIM) * gaussianNum + n0;
            DataCopyPad(inCur[GRAD_PLANE_G00 * planeStride + ubOff], vRotmatGM[vRotmatBase], vCopyParams, padParams);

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
        LocalTensor<float> inCur = inTensor[parity * IN_TAIL_DIM * taskNumPerLoop];
        LocalTensor<float> outCur = outTensor[parity * QUAT_TAIL_DIM * taskNumPerLoop];
        if (k >= DB_NUM) {
            WaitFlag<HardEvent::MTE3_V>(parity);  // MTE3 has finished reading the same-parity output buffer
        }
        ComputeReg(inCur, outCur);
        SetFlag<HardEvent::V_MTE2>(parity);  // input buffer may be refilled
        SetFlag<HardEvent::V_MTE3>(parity);  // output buffer ready for write-back
    }

    // normalize + combos + g + dot + chain, all in registers.
    // Instruction count per 64-lane block (ALU/select, excluding 13 loads + 4 stores): 54
    // (was 69). Key compressions: degenerate lanes zeroed by ZEROING mask instead of inv_s
    // Select + 4 output Selects; g computed without the outer x2 (the factor 2 is folded into
    // invRaw2 = 2 * invRaw, bitwise equivalent); projection uses in-place MulAddDst with -dot.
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

                // ---- load quat (4) + upstream gradient planes G00..G22 (9) ----
                MicroAPI::RegTensor<float> w, x, y, z;
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    w, pIn + QUAT_PLANE_W * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    x, pIn + QUAT_PLANE_X * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    y, pIn + QUAT_PLANE_Y * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    z, pIn + QUAT_PLANE_Z * stride + off, 1, all);
                MicroAPI::RegTensor<float> g00, g01, g02, g10, g11, g12, g20, g21, g22;
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g00, pIn + GRAD_PLANE_G00 * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g01, pIn + GRAD_PLANE_G01 * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g02, pIn + GRAD_PLANE_G02 * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g10, pIn + GRAD_PLANE_G10 * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g11, pIn + GRAD_PLANE_G11 * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g12, pIn + GRAD_PLANE_G12 * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g20, pIn + GRAD_PLANE_G20 * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g21, pIn + GRAD_PLANE_G21 * stride + off, 1, all);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    g22, pIn + GRAD_PLANE_G22 * stride + off, 1, all);

                // ---- safe normalize (identical to fwd): norm_sq = w^2 + x^2 + y^2 + z^2 ----
                MicroAPI::RegTensor<float> normSq, sqrtNs, invRaw;
                MicroAPI::Mul(normSq, w, w, all);
                MicroAPI::MulAddDst(normSq, x, x, all);
                MicroAPI::MulAddDst(normSq, y, y, all);
                MicroAPI::MulAddDst(normSq, z, z, all);
                // degenerate = norm_sq < 1e-7f (strict; NaN compares false -> normalized branch, IEEE propagation)
                MicroAPI::MaskReg degen, notDegen;
                MicroAPI::Compares<float, CMPMODE::LT>(degen, normSq, NORM_EPS_FLOAT, all);
                MicroAPI::Not(notDegen, degen, all);
                // inv_s = 1 / sqrt(norm_sq) (Sqrt -> Div); degenerate lanes are masked out below
                MicroAPI::Sqrt(sqrtNs, normSq, all);
                MicroAPI::Div(invRaw, one, sqrtNs, all);
                // q_hat: degenerate lanes -> (1, 0, 0, 0); otherwise q * inv_s
                MicroAPI::RegTensor<float> wh, xh, yh, zh;
                MicroAPI::Mul(xh, x, invRaw, notDegen);
                MicroAPI::Mul(yh, y, invRaw, notDegen);
                MicroAPI::Mul(zh, z, invRaw, notDegen);
                MicroAPI::Mul(wh, w, invRaw, notDegen);
                MicroAPI::Select(wh, one, wh, degen);

                // ---- symmetric / antisymmetric combinations of G ----
                MicroAPI::RegTensor<float> s01, s02, s12, d21, d02, d10;
                MicroAPI::Add(s01, g01, g10, all);
                MicroAPI::Add(s02, g02, g20, all);
                MicroAPI::Add(s12, g12, g21, all);
                MicroAPI::Sub(d21, g21, g12, all);
                MicroAPI::Sub(d02, g02, g20, all);
                MicroAPI::Sub(d10, g10, g01, all);
                // diagonal coefficients -2*(G11+G22), -2*(G00+G22), -2*(G00+G11) (spec's -4 after x2)
                MicroAPI::RegTensor<float> dx, dy, dz;
                MicroAPI::Add(dx, g11, g22, all);
                MicroAPI::Muls(dx, dx, ROTMAT_COEFF, all);
                MicroAPI::Add(dy, g00, g22, all);
                MicroAPI::Muls(dy, dy, ROTMAT_COEFF, all);
                MicroAPI::Add(dz, g00, g11, all);
                MicroAPI::Muls(dz, dz, ROTMAT_COEFF, all);

                // ---- half gradient g/2 = dL/dq_hat / 2 (the x2 factor is folded into invRaw2) ----
                MicroAPI::RegTensor<float> gw, gx, gy, gz;
                // gw/2 = x*d21 + y*d02 + z*d10
                MicroAPI::Mul(gw, xh, d21, all);
                MicroAPI::MulAddDst(gw, yh, d02, all);
                MicroAPI::MulAddDst(gw, zh, d10, all);
                // gx/2 = y*s01 + z*s02 + x*dx + w*d21
                MicroAPI::Mul(gx, yh, s01, all);
                MicroAPI::MulAddDst(gx, zh, s02, all);
                MicroAPI::MulAddDst(gx, xh, dx, all);
                MicroAPI::MulAddDst(gx, wh, d21, all);
                // gy/2 = x*s01 + z*s12 + y*dy + w*d02
                MicroAPI::Mul(gy, xh, s01, all);
                MicroAPI::MulAddDst(gy, zh, s12, all);
                MicroAPI::MulAddDst(gy, yh, dy, all);
                MicroAPI::MulAddDst(gy, wh, d02, all);
                // gz/2 = x*s02 + y*s12 + z*dz + w*d10
                MicroAPI::Mul(gz, xh, s02, all);
                MicroAPI::MulAddDst(gz, yh, s12, all);
                MicroAPI::MulAddDst(gz, zh, dz, all);
                MicroAPI::MulAddDst(gz, wh, d10, all);

                // ---- dot/2 = (g/2).q_hat; projection in place: g/2 - q_hat * dot/2 ----
                MicroAPI::RegTensor<float> dot, negDot;
                MicroAPI::Mul(dot, gw, wh, all);
                MicroAPI::MulAddDst(dot, gx, xh, all);
                MicroAPI::MulAddDst(dot, gy, yh, all);
                MicroAPI::MulAddDst(dot, gz, zh, all);
                MicroAPI::Muls(negDot, dot, -1.0f, all);
                MicroAPI::MulAddDst(gw, wh, negDot, all);
                MicroAPI::MulAddDst(gx, xh, negDot, all);
                MicroAPI::MulAddDst(gy, yh, negDot, all);
                MicroAPI::MulAddDst(gz, zh, negDot, all);

                // ---- v_k = (g_k - q_hat_k * dot) * inv_s = (g/2)_k * (2 * inv_s) ----
                // ZEROING mask forces degenerate lanes to +0.0 regardless of g (priority over IEEE).
                MicroAPI::RegTensor<float> invRaw2, v;
                MicroAPI::Muls(invRaw2, invRaw, TWO_FLOAT_VALUE, all);
                MicroAPI::Mul(v, gw, invRaw2, notDegen);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + VQUAT_PLANE_VW * stride + off, v, 1, all);
                MicroAPI::Mul(v, gx, invRaw2, notDegen);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + VQUAT_PLANE_VX * stride + off, v, 1, all);
                MicroAPI::Mul(v, gy, invRaw2, notDegen);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + VQUAT_PLANE_VY * stride + off, v, 1, all);
                MicroAPI::Mul(v, gz, invRaw2, notDegen);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    pOut + VQUAT_PLANE_VZ * stride + off, v, 1, all);
            }
        }
    }

    // UB -> GM for one tile: one strided DataCopyPad per batch segment (blockCount = 4 v_quat
    // planes), writing exactly realSamples elements per plane (padded lanes never reach GM).
    __aicore__ inline void CopyOut(uint32_t k)
    {
        SetLoopParams(k);
        const uint32_t parity = k % DB_NUM;
        LocalTensor<float> outCur = outTensor[parity * QUAT_TAIL_DIM * taskNumPerLoop];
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
            DataCopyExtParams copyParams{static_cast<uint16_t>(QUAT_TAIL_DIM), realSamples * FLOAT_SIZE,
                                         srcStride, dstStride, 0};
            const uint64_t gmBase = (static_cast<uint64_t>(batchIdx) * QUAT_TAIL_DIM) * gaussianNum + n0;
            DataCopyPad(vQuatGM[gmBase], outCur[ubOff], copyParams);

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
    GlobalTensor<float> vRotmatGM;
    GlobalTensor<float> vQuatGM;

    uint32_t batchSizeNum, gaussianNum, taskNumPerScore, taskNumPerLcore;
    uint32_t numLcore, taskNumPerLoop;
    uint32_t blocksPerBatch, tBlocks;
    uint32_t taskNumPerCore, taskStart;
    uint32_t curBlocks, blockStart, taskNumPerCurLoop;
    uint64_t blockIndex;
};

extern "C" __global__ __aicore__ void quat_to_rotmat_bwd(GM_ADDR quat, GM_ADDR v_rotmat, GM_ADDR v_quat,
                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(1)) {
        KernelQuatToRotmatBwd op;
        op.Init(quat, v_rotmat, v_quat, &tilingData, &pipe);
        op.Process();
    }
}
