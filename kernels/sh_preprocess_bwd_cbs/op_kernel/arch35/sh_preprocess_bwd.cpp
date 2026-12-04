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
#include "kernel_utils.h"

using namespace AscendC;
using namespace std;

constexpr uint32_t AXIS_NUM = 3;
constexpr uint32_t ALIGN_VAL = 8;
constexpr uint32_t REG_LEN = 64; // 1 vector register = 64 floats (256 bytes)
constexpr int32_t FLOAT_SIZE_B = 4;

// camera matrix [4, 4] layout helpers (row-major)
constexpr uint32_t CAM_MAT_ROW = 4;
constexpr uint32_t CAM_COL_TRANS = 3; // translation column index (col 3)
constexpr uint32_t CAM_TRANS_ROWS = 3; // rows holding translation (row 0..2)
constexpr uint32_t CAM_REDUCE_NUM = 3; // running-sum slots: one per axis
constexpr uint32_t REDUCE_WORK_REPEAT = 16; // shared reduce tmp: REG_LEN*16 floats
constexpr uint32_t REDUCE_ALIGN = 8; // 32B UB alignment for vector reduce slots

__aicore__ inline uint32_t Align8(uint32_t v)
{
    return ((v + ALIGN_VAL - 1) / ALIGN_VAL) * ALIGN_VAL;
}

__aicore__ inline uint32_t Align64(uint32_t v)
{
    return ((v + REG_LEN - 1) / REG_LEN) * REG_LEN;
}

class ShPreprocessBwdKernel {
public:
    __aicore__ inline ShPreprocessBwdKernel() {}

    __aicore__ inline void GetTilingData(const ShPreprocessBwdCbsTilingData *td)
    {
        gaussianNum_ = td->gaussianNum;
        taskNumPerLoop_ = td->taskNumPerLoop;
        taskNumPerCore_ = td->taskNumPerCore;
    }

    __aicore__ inline void Init(GM_ADDR means, GM_ADDR camtoworlds, GM_ADDR raysD,
                                GM_ADDR vRaysD, GM_ADDR vMeans, GM_ADDR vCamtoworlds,
                                const ShPreprocessBwdCbsTilingData *td, TPipe *pipe)
    {
        GetTilingData(td);
        pipe_ = pipe;
        blockIdx_ = GetBlockIdx();

        taskStartIdx_ = blockIdx_ * taskNumPerCore_;
        if (taskStartIdx_ >= gaussianNum_) {
            taskNumPerCore_ = 0;
            taskLoop_ = 0;
            taskLoopActive_ = false;
        } else {
            if (taskStartIdx_ + taskNumPerCore_ > gaussianNum_) {
                taskNumPerCore_ = gaussianNum_ - taskStartIdx_;
            }
            if (taskNumPerCore_ <= 0) {
                taskLoop_ = 0;
                taskLoopActive_ = false;
            } else {
                taskLoop_ = (taskNumPerCore_ + taskNumPerLoop_ - 1) / taskNumPerLoop_;
                taskLoopActive_ = true;
            }
        }

        uint32_t loopAli = Align8(taskNumPerLoop_);
        uint32_t chMax = Align64(loopAli);
        uint32_t axisBuf = chMax * AXIS_NUM * FLOAT_SIZE_B;

        pipe_->InitBuffer(dirsBuf_, axisBuf);
        pipe_->InitBuffer(vRaysDBuf_, axisBuf);
        pipe_->InitBuffer(raysDBuf_, axisBuf);
        pipe_->InitBuffer(normBuf_, chMax * FLOAT_SIZE_B);
        // cam-gradient accumulation: 1 reduce result per axis + running sum, plus
        // a shared intermediate buffer big enough for the largest per-loop reduce.
        pipe_->InitBuffer(redDstBuf_, CAM_REDUCE_NUM * REDUCE_ALIGN * FLOAT_SIZE_B);
        pipe_->InitBuffer(redSumBuf_, CAM_REDUCE_NUM * REDUCE_ALIGN * FLOAT_SIZE_B);
        pipe_->InitBuffer(redWorkBuf_, REG_LEN * REDUCE_WORK_REPEAT * FLOAT_SIZE_B);

        dirsTensor_ = dirsBuf_.Get<float>();
        vRaysDTensor_ = vRaysDBuf_.Get<float>();
        raysDTensor_ = raysDBuf_.Get<float>();
        normTensor_ = normBuf_.Get<float>();
        redDst_ = redDstBuf_.Get<float>();
        redSum_ = redSumBuf_.Get<float>();
        redWork_ = redWorkBuf_.Get<float>();

        Duplicate(redSum_, 0.0f, CAM_REDUCE_NUM * REDUCE_ALIGN);

        meansGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(means),
                                 AXIS_NUM * gaussianNum_);
        camtoworldsGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(camtoworlds), 16);
        raysDGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(raysD),
                                 AXIS_NUM * gaussianNum_);
        vRaysDGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vRaysD),
                                  AXIS_NUM * gaussianNum_);
        vMeansGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vMeans),
                                  AXIS_NUM * gaussianNum_);
        vCamtoworldsPtr_ = reinterpret_cast<__gm__ float *>(vCamtoworlds);
    }

    __aicore__ inline void Process()
    {
        rayOx_ = camtoworldsGM_.GetValue(0 * CAM_MAT_ROW + CAM_COL_TRANS);
        rayOy_ = camtoworldsGM_.GetValue(1 * CAM_MAT_ROW + CAM_COL_TRANS);
        rayOz_ = camtoworldsGM_.GetValue(2 * CAM_MAT_ROW + CAM_COL_TRANS);

        if (taskLoopActive_) {
            MainLoop();
        }

        // collapse the per-axis running sums to scalars (single V->S sync here,
        // not in the hot loop)
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        float sumX = redSum_.GetValue(0 * REDUCE_ALIGN);
        float sumY = redSum_.GetValue(1 * REDUCE_ALIGN);
        float sumZ = redSum_.GetValue(2 * REDUCE_ALIGN);

        // ---- cross-core reduction via atomic accumulation ----
        // camtoworlds[0,:3,3] == rays_o and rays_d = n(means - rays_o), so
        // v_camtoworlds[0,:3,3] = -sum(v_means) over all gaussians. Each launched
        // core atomically accumulates its local partial (v_means summed per axis)
        // into the pre-zeroed v_camtoworlds output (row-major col 3, rows 0..2).
        // Atomic RMW at the memory controller makes the cross-core sum
        // deterministic regardless of interleaving; idle cores add 0. All other
        // entries stay 0 because the output was zero-initialized by the caller.
        // Only camera 0 receives a gradient (the kernel only uses camera 0).
        AtomicAdd(vCamtoworldsPtr_ + 0 * CAM_MAT_ROW + CAM_COL_TRANS, -sumX);
        AtomicAdd(vCamtoworldsPtr_ + 1 * CAM_MAT_ROW + CAM_COL_TRANS, -sumY);
        AtomicAdd(vCamtoworldsPtr_ + 2 * CAM_MAT_ROW + CAM_COL_TRANS, -sumZ);
    }

    __aicore__ inline void MainLoop()
    {
        for (uint32_t loop = 0; loop < taskLoop_; loop++) {
            uint32_t realNum = taskNumPerLoop_;
            if (loop == taskLoop_ - 1) {
                realNum = taskNumPerCore_ - loop * taskNumPerLoop_;
            }
            uint32_t aliNum = Align8(realNum);
            uint32_t ch = Align64(aliNum);
            uint32_t gOff = loop * taskNumPerLoop_;

            // load means, rays_d, v_rays_d (aligned, pad-safe)
            {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                CopyInChannels3(dirsTensor_, meansGM_, gOff, ch, aliNum);
                CopyInChannels3(raysDTensor_, raysDGM_, gOff, ch, aliNum);
                CopyInChannels3(vRaysDTensor_, vRaysDGM_, gOff, ch, aliNum);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }

            // d = means - rays_o ; ||d||^2 accumulated in A5 vector registers,
            // only norm_sq spilled to UB. sqrt runs on UB.
            ComputeNormSquare(ch);
            Sqrt(normTensor_, normTensor_, aliNum);

            // numerator = v_rays_d - (rays_d . v_rays_d) * rays_d computed in
            // registers, then divided by ||d|| on UB.
            ComputeNumerator(ch);
            Div(vRaysDTensor_, vRaysDTensor_, normTensor_, aliNum);
            Div(vRaysDTensor_[ch], vRaysDTensor_[ch], normTensor_, aliNum);
            Div(vRaysDTensor_[ch * 2], vRaysDTensor_[ch * 2], normTensor_, aliNum);

            // store v_means (real length, pad-safe)
            {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                CopyOutChannels3(vMeansGM_, gOff, vRaysDTensor_, realNum, ch);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            }

            // ---- accumulate local partial of v_means per axis (all vector pipe) ----
            // v_camtoworlds[0,:3,3] = -sum(v_means) over all gaussians. Reduce each
            // channel over exactly realNum valid elements (ignores cross-channel
            // padding), then fold the per-loop scalar into a persistent running sum.
            // No scalar read / V->S sync inside the hot loop.
            AccumulateCamGrad(ch, realNum);
        }
    }

    __aicore__ inline void AccumulateCamGrad(uint32_t ch, uint32_t realNum)
    {
        ReduceSum(redDst_[0 * REDUCE_ALIGN], vRaysDTensor_, redWork_, static_cast<int32_t>(realNum));
        ReduceSum(redDst_[1 * REDUCE_ALIGN], vRaysDTensor_[ch], redWork_, static_cast<int32_t>(realNum));
        ReduceSum(redDst_[2 * REDUCE_ALIGN], vRaysDTensor_[2 * ch], redWork_, static_cast<int32_t>(realNum));
        Add(redSum_[0 * REDUCE_ALIGN], redSum_[0 * REDUCE_ALIGN], redDst_[0 * REDUCE_ALIGN], 1);
        Add(redSum_[1 * REDUCE_ALIGN], redSum_[1 * REDUCE_ALIGN], redDst_[1 * REDUCE_ALIGN], 1);
        Add(redSum_[2 * REDUCE_ALIGN], redSum_[2 * REDUCE_ALIGN], redDst_[2 * REDUCE_ALIGN], 1);
    }

    __aicore__ inline void CopyInChannels3(LocalTensor<float> dst, GlobalTensor<float> src,
                                            uint32_t colOff, uint32_t ch, uint32_t aliNum)
    {
        for (uint32_t c = 0; c < AXIS_NUM; c++) {
            DataCopyExtParams params{1, aliNum * FLOAT_SIZE_B, 0, 0, 0};
            DataCopyPadExtParams<float> pad{true, 0, 0, 0.0f};
            DataCopyPad(dst[c * ch], src[taskStartIdx_ + colOff + c * gaussianNum_], params, pad);
        }
    }

    __aicore__ inline void CopyOutChannels3(GlobalTensor<float> dst, uint32_t colOff,
                                         LocalTensor<float> src, uint32_t realNum, uint32_t ch)
    {
        for (uint32_t c = 0; c < AXIS_NUM; c++) {
            DataCopyExtParams params{1, realNum * FLOAT_SIZE_B, 0, 0, 0};
            DataCopyPad(dst[taskStartIdx_ + colOff + c * gaussianNum_], src[c * ch], params);
        }
    }

    // ||d|| = sqrt((mens-roy).^2 accumulated in registers). stores norm_sq per
    // 64-float slice to UB; sqrt is applied on UB afterwards.
    __aicore__ inline void ComputeNormSquare(uint32_t ch)
    {
        __ubuf__ float *meansP = reinterpret_cast<__ubuf__ float *>(dirsTensor_.GetPhyAddr());
        __ubuf__ float *normP = reinterpret_cast<__ubuf__ float *>(normTensor_.GetPhyAddr());
        float rox = rayOx_;
        float roy = rayOy_;
        float roz = rayOz_;

        for (uint32_t off = 0; off < ch; off += REG_LEN) {
            __ubuf__ float *mxP = meansP + off;
            __ubuf__ float *myP = meansP + off + ch;
            __ubuf__ float *mzP = meansP + off + ch * 2;
            __ubuf__ float *rnP = normP + off;

            __VEC_SCOPE__
            {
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

                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(rnP, rn, 1, mask);
            }
        }
    }

    // numerator = v_rays_d - (rays_d . v_rays_d) * rays_d, computed per 64-float
    // slice in registers; division by ||d|| runs on UB afterwards.
    __aicore__ inline void ComputeNumerator(uint32_t ch)
    {
        __ubuf__ float *raysP = reinterpret_cast<__ubuf__ float *>(raysDTensor_.GetPhyAddr());
        __ubuf__ float *vP = reinterpret_cast<__ubuf__ float *>(vRaysDTensor_.GetPhyAddr());

        for (uint32_t off = 0; off < ch; off += REG_LEN) {
            __ubuf__ float *rxP = raysP + off;
            __ubuf__ float *ryP = raysP + off + ch;
            __ubuf__ float *rzP = raysP + off + ch * 2;
            __ubuf__ float *vxP = vP + off;
            __ubuf__ float *vyP = vP + off + ch;
            __ubuf__ float *vzP = vP + off + ch * 2;

            __VEC_SCOPE__
            {
                MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
                MicroAPI::RegTensor<float> rx, ry, rz, vx, vy, vz;
                MicroAPI::RegTensor<float> s, dot;

                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(rx, rxP, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(ry, ryP, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(rz, rzP, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(vx, vxP, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(vy, vyP, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(vz, vzP, 1, mask);

                // dot = rx*vx + ry*vy + rz*vz
                MicroAPI::Mul<float>(dot, rx, vx, mask);
                MicroAPI::Mul<float>(s, ry, vy, mask);
                MicroAPI::Add<float>(dot, dot, s, mask);
                MicroAPI::Mul<float>(s, rz, vz, mask);
                MicroAPI::Add<float>(dot, dot, s, mask);

                // vx = vx - dot*rx, etc.
                MicroAPI::Mul<float>(s, dot, rx, mask);
                MicroAPI::Sub<float>(vx, vx, s, mask);
                MicroAPI::Mul<float>(s, dot, ry, mask);
                MicroAPI::Sub<float>(vy, vy, s, mask);
                MicroAPI::Mul<float>(s, dot, rz, mask);
                MicroAPI::Sub<float>(vz, vz, s, mask);
                
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(vxP, vx, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(vyP, vy, 1, mask);
                MicroAPI::DataCopy<float, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(vzP, vz, 1, mask);
            }
        }
    }

private:
    TPipe *pipe_;
    uint32_t blockIdx_;
    uint32_t gaussianNum_;
    uint32_t taskNumPerLoop_, taskNumPerCore_, taskLoop_;
    uint32_t taskStartIdx_;
    bool taskLoopActive_;
    float rayOx_, rayOy_, rayOz_;

    TBuf<TPosition::VECCALC> dirsBuf_, vRaysDBuf_, raysDBuf_, normBuf_;
    TBuf<TPosition::VECCALC> redDstBuf_, redSumBuf_, redWorkBuf_;
    LocalTensor<float> dirsTensor_, vRaysDTensor_, raysDTensor_, normTensor_;
    LocalTensor<float> redDst_, redSum_, redWork_;

    GlobalTensor<float> meansGM_, camtoworldsGM_, raysDGM_, vRaysDGM_, vMeansGM_;
    __gm__ float *vCamtoworldsPtr_;
};

extern "C" __global__ __aicore__ void sh_preprocess_bwd_cbs(GM_ADDR means, GM_ADDR camtoworlds,
                                                    GM_ADDR raysD, GM_ADDR vRaysD,
                                                    GM_ADDR vMeans, GM_ADDR vCamtoworlds, 
                                                    GM_ADDR workspace,
                                                    GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(1)) {
        ShPreprocessBwdKernel op;
        op.Init(means, camtoworlds, raysD, vRaysD, vMeans, vCamtoworlds, &tilingData, &pipe);
        op.Process();
    }
}