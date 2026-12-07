/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;
using namespace std;

constexpr uint32_t AXIS_NUM = 3;
constexpr uint32_t ALIGN_VAL = 8; // 8 floats = 32 bytes
constexpr uint32_t REG_LEN = 64;  // 1 vector register = 64 floats (256 bytes)
constexpr int32_t FLOAT_SIZ = 4;

__aicore__ inline uint32_t Align8(uint32_t v)
{
    return ((v + ALIGN_VAL - 1) / ALIGN_VAL) * ALIGN_VAL;
}

__aicore__ inline uint32_t Align64(uint32_t v)
{
    return ((v + REG_LEN - 1) / REG_LEN) * REG_LEN;
}

class ShPreprocessKernel {
public:
    __aicore__ inline ShPreprocessKernel()
    {
    }

    __aicore__ inline void GetTilingData(const ShPreprocessTilingData *td)
    {
        gaussianNum_ = td->gaussianNum;
        taskNumPerLoop_ = td->taskNumPerLoop;
        taskNumPerCore_ = td->taskNumPerCore;
    }

    __aicore__ inline void Init(GM_ADDR camtoworlds, GM_ADDR means, GM_ADDR raysDOut, const ShPreprocessTilingData *td,
                                TPipe *pipe)
    {
        GetTilingData(td);
        pipe_ = pipe;
        blockIdx_ = GetBlockIdx();
        taskLoop_ = 0; // idle cores leave Process() immediately

        taskStartIdx_ = blockIdx_ * taskNumPerCore_;
        if (taskStartIdx_ >= gaussianNum_) {
            taskNumPerCore_ = 0;
            return;
        }
        if (taskStartIdx_ + taskNumPerCore_ > gaussianNum_) {
            taskNumPerCore_ = gaussianNum_ - taskStartIdx_;
        }
        if (taskNumPerCore_ <= 0)
            return;

        taskLoop_ = (taskNumPerCore_ + taskNumPerLoop_ - 1) / taskNumPerLoop_;

        // UB budget (bytes). taskNumPerLoop_ is 8-aligned from tiling.
        // Channels are padded to a 64-float (register) stride so the REG compute
        // path can process full 64-lane register blocks without partial masks.
        uint32_t loopAli = Align8(taskNumPerLoop_);
        uint32_t chMax = Align64(loopAli);
        uint32_t axisBuf = chMax * AXIS_NUM * FLOAT_SIZ; // 3 channels per slot, 64-aligned

        // 4-way double buffer, per standard ping/pong pipeline:
        // meansBuf_ = 2 input slots, dirsBuf_ = 2 output slots, normBuf_ = 1 shared norm.
        // Event id encodes the slot: slot0 -> EVENT_ID0, slot1 -> EVENT_ID1 (see Process).
        halfFloats_ = chMax * AXIS_NUM;
        pipe_->InitBuffer(meansBuf_, 2 * axisBuf);
        pipe_->InitBuffer(dirsBuf_, 2 * axisBuf);
        pipe_->InitBuffer(normBuf_, chMax * FLOAT_SIZ);

        meansTensor_ = meansBuf_.Get<float>();
        dirsTensor_ = dirsBuf_.Get<float>();
        normTensor_ = normBuf_.Get<float>();

        meansGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(means), AXIS_NUM * gaussianNum_);
        camtoworldsGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(camtoworlds), 4 * 4);
        raysDGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(raysDOut), AXIS_NUM * gaussianNum_);
    }

    // Number of float elements in a loop (tail-aware).
    __aicore__ inline uint32_t LoopRealNum(uint32_t localLoop)
    {
        uint32_t realNum = taskNumPerLoop_;
        if (localLoop == taskLoop_ - 1) {
            realNum = taskNumPerCore_ - localLoop * taskNumPerLoop_;
        }
        return realNum;
    }

    // Standard ping/pong double-buffer pipeline (per the canonical AscendC pattern).
    // Four UB slots: means[2] (input) and dirs[2] (output). Each slot uses its own event id:
    // slot0 -> EVENT_ID0, slot1 -> EVENT_ID1.
    // Every wait_flag consumes a set_flag that was already issued BEFORE it:
    //   - (V->MTE2, e): input slot writable   <- init set, or compute(i-2) "done reading input"
    //   - (MTE2->V, e): input copied          <- set right before its own wait (same iteration)
    //   - (V->MTE3, e): output ready          <- set right before its own wait (same iteration)
    //   - (MTE3->V, e): output slot writable  <- init set, or copyout(i-2) done
    // => no wait depends on a set that comes later: no self-deadlock, no cross-slot FIFO mixing.
    // Slot parity alternates every loop, so copy-in of loop i+1 overlaps with the
    // copy-out of loop i instead of waiting for it (the serial single-buffer stall).
    __aicore__ inline void Process()
    {
        if (taskLoop_ == 0)
            return;
        rayOx_ = camtoworldsGM_.GetValue(0 * 4 + 3);
        rayOy_ = camtoworldsGM_.GetValue(1 * 4 + 3);
        rayOz_ = camtoworldsGM_.GetValue(2 * 4 + 3);

        // ---- init: both input slots and both output slots are initially writable ----
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); // input slot0 writable
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); // input slot1 writable
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); // output slot0 writable
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); // output slot1 writable

        for (uint32_t k = 0; k < taskLoop_; k++) {
            uint32_t slot = k & 1;
            uint32_t ev = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
            uint32_t inOff = slot * halfFloats_;
            uint32_t outOff = slot * halfFloats_;
            uint32_t realNum = LoopRealNum(k);
            uint32_t aliNum = Align8(realNum);
            uint32_t ch = Align64(aliNum);
            uint32_t gOff = k * taskNumPerLoop_;

            // ---------- MTE2: copy in ----------
            // wait vector done with this input slot (init signal on first use).
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            CopyInChannels(meansTensor_[inOff], meansGM_, gOff, ch, aliNum);
            set_flag(PIPE_MTE2, PIPE_V, ev); // input copied -> vector may read

            // ---------- VECTOR: compute ----------
            wait_flag(PIPE_MTE2, PIPE_V, ev); // input ready
            wait_flag(PIPE_MTE3, PIPE_V, ev); // output slot writable (prev copyout done/init)
            ComputeDirsNormSquare(ch, meansTensor_[inOff], dirsTensor_[outOff]);
            Sqrt(normTensor_, normTensor_, aliNum);
            Div(dirsTensor_[outOff], dirsTensor_[outOff], normTensor_, aliNum);
            Div(dirsTensor_[outOff + ch], dirsTensor_[outOff + ch], normTensor_, aliNum);
            Div(dirsTensor_[outOff + 2 * ch], dirsTensor_[outOff + 2 * ch], normTensor_, aliNum);
            set_flag(PIPE_V, PIPE_MTE2, ev); // vector done reading input -> MTE2 may overwrite
            set_flag(PIPE_V, PIPE_MTE3, ev); // output ready -> MTE3 may read

            // ---------- MTE3: copy out ----------
            wait_flag(PIPE_V, PIPE_MTE3, ev); // MTE3 waits vector output
            CopyOutChannels(raysDGM_, gOff, dirsTensor_[outOff], realNum, ch);
            set_flag(PIPE_MTE3, PIPE_V, ev); // output copied -> vector may overwrite slot
        }

        // ---- drain: consume remaining slot-return events ----
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }

    // Copy 3 channels [c][n] from GM starting at column taskStartIdx_+colOff into dst[c*ch].
    // Reads  aliNum (8-aligned) per channel with pad for out-of-range (over N) tail.
    __aicore__ inline void CopyInChannels(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t colOff, uint32_t ch,
                                          uint32_t aliNum)
    {
        for (uint32_t c = 0; c < AXIS_NUM; c++) {
            DataCopyExtParams params{1, aliNum * FLOAT_SIZ, 0, 0, 0};
            DataCopyPadExtParams<float> pad{true, 0, 0, 0.0f};
            DataCopyPad(dst[c * ch], src[taskStartIdx_ + c * gaussianNum_ + colOff], params, pad);
        }
    }

    // Copy out 3 channels [c][n] to GM at column taskStartIdx_+colOff, exact length realNum.
    __aicore__ inline void CopyOutChannels(GlobalTensor<float> dst, uint32_t colOff, LocalTensor<float> src,
                                           uint32_t realNum, uint32_t ch)
    {
        for (uint32_t c = 0; c < AXIS_NUM; c++) {
            DataCopyExtParams params{1, realNum * FLOAT_SIZ, 0, 0, 0};
            DataCopyPad(dst[taskStartIdx_ + c * gaussianNum_ + colOff], src[c * ch], params);
        }
    }

    // rays_d arithmetic fused in A5 vector registers (MicroAPI/RegBase). For each
    // 64-float register slice: dx=means_x-rox, etc.; rn = dx*dx+dy*dy+dz*dz.
    // Only dirs (numerator) and norm_sq are written back to UB for the UB-side
    // sqrt and division. meansT is offset to the current ping/pong half; dirsT is the
    // matching output half.
    __aicore__ inline void ComputeDirsNormSquare(uint32_t ch, LocalTensor<float> meansT, LocalTensor<float> dirsT)
    {
        __ubuf__ float *meansP = reinterpret_cast<__ubuf__ float *>(meansT.GetPhyAddr());
        __ubuf__ float *dirsP = reinterpret_cast<__ubuf__ float *>(dirsT.GetPhyAddr());
        __ubuf__ float *normP = reinterpret_cast<__ubuf__ float *>(normTensor_.GetPhyAddr());
        float rox = rayOx_;
        float roy = rayOy_;
        float roz = rayOz_;
        __VEC_SCOPE__
        {
            for (uint16_t off = 0; off < ch; off += REG_LEN) { // loop hoisted into the microcode
                __ubuf__ float *mxP = meansP + off;
                __ubuf__ float *myP = meansP + ch + off;
                __ubuf__ float *mzP = meansP + 2 * ch + off;
                __ubuf__ float *dxP = dirsP + off;
                __ubuf__ float *dyP = dirsP + ch + off;
                __ubuf__ float *dzP = dirsP + 2 * ch + off;
                __ubuf__ float *rnP = normP + off;
                MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
                MicroAPI::RegTensor<float> mx, my, mz;
                MicroAPI::RegTensor<float> dx, dy, dz;
                MicroAPI::RegTensor<float> s, rn;

                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(mx, mxP, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(my, myP, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(mz, mzP, 1, mask);

                MicroAPI::Adds<float>(dx, mx, -rox, mask);
                MicroAPI::Adds<float>(dy, my, -roy, mask);
                MicroAPI::Adds<float>(dz, mz, -roz, mask);

                MicroAPI::Mul<float>(s, dx, dx, mask);
                MicroAPI::Mul<float>(rn, dy, dy, mask);
                MicroAPI::Add<float>(rn, rn, s, mask);
                MicroAPI::Mul<float>(s, dz, dz, mask);
                MicroAPI::Add<float>(rn, rn, s, mask);

                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dxP, dx, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dyP, dy, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dzP, dz, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(rnP, rn, 1, mask);
            }
        }
    }

private:
    TPipe *pipe_;
    uint32_t blockIdx_;
    uint32_t gaussianNum_;
    uint32_t taskNumPerLoop_, taskNumPerCore_, taskLoop_;
    uint32_t taskStartIdx_;
    uint32_t halfFloats_;
    float rayOx_, rayOy_, rayOz_;

    TBuf<TPosition::VECCALC> meansBuf_, dirsBuf_, normBuf_;
    LocalTensor<float> meansTensor_, dirsTensor_, normTensor_;

    GlobalTensor<float> meansGM_, camtoworldsGM_, raysDGM_;
};

extern "C" __global__ __aicore__ void sh_preprocess(GM_ADDR camtoworlds, GM_ADDR means, GM_ADDR raysD,
                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(1)) {
        ShPreprocessKernel op;
        op.Init(camtoworlds, means, raysD, &tilingData, &pipe);
        op.Process();
    }
}
