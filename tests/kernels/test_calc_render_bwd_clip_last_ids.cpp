/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Kernel-level A5 test for calc_render_bwd_clip_last_ids densification signals.
//
// Scene: one tile, one contributing gaussian (id 0), one contributing pixel
// (pixel 0, lastIds[0]=0). gaussian 1 is never referenced by the schedule, so
// its signals must stay at the caller-provided initial value.
//
// Covers the support_features gating contract:
//   mask 12 (both)  -> alphaMax > 0, gradAbs > 0, vGs finite
//   mask  4 (alpha) -> alphaMax written, gradAbs untouched
//   mask  8 (grad)  -> gradAbs written, alphaMax untouched
//   mask  0 (off)   -> both untouched, vGs unchanged vs mask 12

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_calc_render_bwd_clip_lastids.h"
#include "test_utils.h"

using namespace std;

namespace {

constexpr int32_t SF_ALPHA_MAX = 1 << 2;
constexpr int32_t SF_GRAD_ABS = 1 << 3;
constexpr int32_t SF_VALPHA = 1 << 4;

struct InputResources {
    void* vColorDeviceAddr = nullptr;
    void* vDepthDeviceAddr = nullptr;
    void* lastCumsumDeviceAddr = nullptr;
    void* errorDeviceAddr = nullptr;
    void* gsDeviceAddr = nullptr;
    void* tileCoordsDeviceAddr = nullptr;
    void* offsetsDeviceAddr = nullptr;
    void* gsIdsDeviceAddr = nullptr;
    void* lastIdsDeviceAddr = nullptr;
    void* vGsDeviceAddr = nullptr;

    aclTensor* vColorTensor = nullptr;
    aclTensor* vDepthTensor = nullptr;
    aclTensor* lastCumsumTensor = nullptr;
    aclTensor* errorTensor = nullptr;
    aclTensor* gsTensor = nullptr;
    aclTensor* tileCoordsTensor = nullptr;
    aclTensor* offsetsTensor = nullptr;
    aclTensor* gsIdsTensor = nullptr;
    aclTensor* lastIdsTensor = nullptr;
    aclTensor* vGsTensor = nullptr;
};

struct SignalOutputs {
    void* alphaMaxDeviceAddr = nullptr;
    void* gradAbsDeviceAddr = nullptr;
    aclTensor* alphaMaxTensor = nullptr;
    aclTensor* gradAbsTensor = nullptr;
};

constexpr int64_t kNGauss = 2;
constexpr int64_t kTileNum = 1;
constexpr int64_t kNPixel = 1024;

int CreateSignalOutputs(SignalOutputs& out, float alphaInit, float gradInit) {
    std::vector<int64_t> alphaShape = {kNGauss};
    std::vector<int64_t> gradShape = {2, kNGauss};
    std::vector<float> alphaHost(GetShapeSize(alphaShape), alphaInit);
    std::vector<float> gradHost(GetShapeSize(gradShape), gradInit);

    int ret = CreateAclTensor(alphaHost, alphaShape, &out.alphaMaxDeviceAddr,
                              aclDataType::ACL_FLOAT, &out.alphaMaxTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;

    ret = CreateAclTensor(gradHost, gradShape, &out.gradAbsDeviceAddr,
                          aclDataType::ACL_FLOAT, &out.gradAbsTensor);
    return ret;
}

void ReleaseSignalOutputs(SignalOutputs& out) {
    if (out.alphaMaxTensor) aclDestroyTensor(out.alphaMaxTensor);
    if (out.gradAbsTensor) aclDestroyTensor(out.gradAbsTensor);
    if (out.alphaMaxDeviceAddr) aclrtFree(out.alphaMaxDeviceAddr);
    if (out.gradAbsDeviceAddr) aclrtFree(out.gradAbsDeviceAddr);
    out = SignalOutputs{};
}

int InitializeInputs(InputResources& res) {
    // Schedule: [binEnds(1) | tileSchedule(1) | tileOffsets(1)] = {1, 0, 1}.
    // VN = S - 2T = 1 -> tile 0 covers gaussian positions [0, 1) -> gsIds[0]=0.
    const int64_t totalGauss = 1;

    // One contributing pixel at (0,0), gaussian at (1.0, 0.5).
    const double dx = 1.0;
    const double dy = 0.5;
    const double c0 = 0.5, c1 = 0.0, c2 = 0.5, opacity = 0.5;
    const double quad = 0.5 * (c0 * dx * dx + 2.0 * c1 * dx * dy + c2 * dy * dy);
    const double weight = std::exp(-quad);
    const double alpha = std::min(0.999, opacity * weight);
    const double logT = std::log(1.0 - alpha);

    std::vector<int64_t> vColorShape = {3, kTileNum, kNPixel};
    std::vector<int64_t> vDepthShape = {1, kTileNum, kNPixel};
    std::vector<int64_t> lastCumsumShape = {kTileNum, kNPixel};
    std::vector<int64_t> errorShape = {kTileNum, kNPixel};
    std::vector<int64_t> gsShape = {kNGauss, 10};
    std::vector<int64_t> tileCoordsShape = {kTileNum, 2, kNPixel};
    std::vector<int64_t> offsetsShape = {3};
    std::vector<int64_t> gsIdsShape = {totalGauss};
    std::vector<int64_t> lastIdsShape = {kTileNum, kNPixel};
    std::vector<int64_t> vGsShape = {kNGauss, 10};

    std::vector<float> vColorHost(GetShapeSize(vColorShape), 1.0f);
    std::vector<float> vDepthHost(GetShapeSize(vDepthShape), 1.0f);
    std::vector<float> lastCumsumHost(GetShapeSize(lastCumsumShape), 0.0f);
    lastCumsumHost[0] = static_cast<float>(logT);
    std::vector<float> errorHost(GetShapeSize(errorShape), 0.0f);
    // gs row 0: mean_x, mean_y, c0, c1, c2, opacity, r, g, b, depth.
    std::vector<float> gsHost(GetShapeSize(gsShape), 0.0f);
    gsHost[0] = 1.0f;
    gsHost[1] = 0.5f;
    gsHost[2] = 0.5f;
    gsHost[3] = 0.0f;
    gsHost[4] = 0.5f;
    gsHost[5] = 0.5f;
    gsHost[6] = 1.0f;
    gsHost[7] = 1.0f;
    gsHost[8] = 1.0f;
    gsHost[9] = 1.0f;

    std::vector<float> tileCoordsHost(GetShapeSize(tileCoordsShape), 0.0f);
    for (int64_t p = 0; p < kNPixel; ++p) {
        tileCoordsHost[p] = static_cast<float>(p % 32);
        tileCoordsHost[kNPixel + p] = static_cast<float>(p / 32);
    }
    std::vector<int64_t> offsetsHost = {1, 0, 1};
    std::vector<int64_t> gsIdsHost = {0};
    std::vector<int32_t> lastIdsHost(GetShapeSize(lastIdsShape), -1);
    lastIdsHost[0] = 0;
    std::vector<float> vGsHost(GetShapeSize(vGsShape), 0.0f);

    int ret = CreateAclTensor(vColorHost, vColorShape, &res.vColorDeviceAddr,
                              aclDataType::ACL_FLOAT, &res.vColorTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(vDepthHost, vDepthShape, &res.vDepthDeviceAddr,
                          aclDataType::ACL_FLOAT, &res.vDepthTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(lastCumsumHost, lastCumsumShape, &res.lastCumsumDeviceAddr,
                          aclDataType::ACL_FLOAT, &res.lastCumsumTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(errorHost, errorShape, &res.errorDeviceAddr,
                          aclDataType::ACL_FLOAT, &res.errorTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(gsHost, gsShape, &res.gsDeviceAddr,
                          aclDataType::ACL_FLOAT, &res.gsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(tileCoordsHost, tileCoordsShape, &res.tileCoordsDeviceAddr,
                          aclDataType::ACL_FLOAT, &res.tileCoordsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(offsetsHost, offsetsShape, &res.offsetsDeviceAddr,
                          aclDataType::ACL_INT64, &res.offsetsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(gsIdsHost, gsIdsShape, &res.gsIdsDeviceAddr,
                          aclDataType::ACL_INT64, &res.gsIdsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(lastIdsHost, lastIdsShape, &res.lastIdsDeviceAddr,
                          aclDataType::ACL_INT32, &res.lastIdsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(vGsHost, vGsShape, &res.vGsDeviceAddr,
                          aclDataType::ACL_FLOAT, &res.vGsTensor);
    return ret;
}

void ReleaseInputs(InputResources& res, void* workspaceAddr, aclrtStream stream, int32_t deviceId) {
    if (res.vColorTensor) aclDestroyTensor(res.vColorTensor);
    if (res.vDepthTensor) aclDestroyTensor(res.vDepthTensor);
    if (res.lastCumsumTensor) aclDestroyTensor(res.lastCumsumTensor);
    if (res.errorTensor) aclDestroyTensor(res.errorTensor);
    if (res.gsTensor) aclDestroyTensor(res.gsTensor);
    if (res.tileCoordsTensor) aclDestroyTensor(res.tileCoordsTensor);
    if (res.offsetsTensor) aclDestroyTensor(res.offsetsTensor);
    if (res.gsIdsTensor) aclDestroyTensor(res.gsIdsTensor);
    if (res.lastIdsTensor) aclDestroyTensor(res.lastIdsTensor);
    if (res.vGsTensor) aclDestroyTensor(res.vGsTensor);

    if (res.vColorDeviceAddr) aclrtFree(res.vColorDeviceAddr);
    if (res.vDepthDeviceAddr) aclrtFree(res.vDepthDeviceAddr);
    if (res.lastCumsumDeviceAddr) aclrtFree(res.lastCumsumDeviceAddr);
    if (res.errorDeviceAddr) aclrtFree(res.errorDeviceAddr);
    if (res.gsDeviceAddr) aclrtFree(res.gsDeviceAddr);
    if (res.tileCoordsDeviceAddr) aclrtFree(res.tileCoordsDeviceAddr);
    if (res.offsetsDeviceAddr) aclrtFree(res.offsetsDeviceAddr);
    if (res.gsIdsDeviceAddr) aclrtFree(res.gsIdsDeviceAddr);
    if (res.lastIdsDeviceAddr) aclrtFree(res.lastIdsDeviceAddr);
    if (res.vGsDeviceAddr) aclrtFree(res.vGsDeviceAddr);

    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (stream) aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int Execute(InputResources &res, SignalOutputs &out, int64_t supportFeatures, aclrtStream stream, void **workspaceAddr,
            uint64_t *workspaceSize, aclTensor *vAlphaTensor = nullptr, aclTensor *bgColorTensor = nullptr)
{
    aclOpExecutor* executor;
    int ret = aclnnCalcRenderBwdClipLastidsGetWorkspaceSize(
        res.vColorTensor, res.vDepthTensor, res.lastCumsumTensor, res.errorTensor, res.gsTensor, res.tileCoordsTensor,
        res.offsetsTensor, res.gsIdsTensor, res.lastIdsTensor, bgColorTensor, vAlphaTensor, supportFeatures,
        res.vGsTensor, out.alphaMaxTensor, out.gradAbsTensor, workspaceSize, &executor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnCalcRenderBwdClipLastidsGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }
    if (*workspaceSize > 0ULL) {
        ret = aclrtMalloc(workspaceAddr, *workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    }
    ret = aclnnCalcRenderBwdClipLastids(*workspaceAddr, *workspaceSize, executor, stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnCalcRenderBwdClipLastids failed. ERROR: %d\n", ret);
        return ret;
    }
    return ACL_SUCCESS;
}

int CopyToHost(void* deviceAddr, std::vector<float>& host) {
    int ret = aclrtMemcpy(host.data(), host.size() * sizeof(float), deviceAddr,
                          host.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("copy device->host failed. ERROR: %d\n", ret);
    }
    return ret;
}

bool Near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

bool CheckBothSignals(const InputResources& res, const SignalOutputs& out) {
    std::vector<float> alpha(kNGauss, 0.0f);
    std::vector<float> grad(2 * kNGauss, 0.0f);
    std::vector<float> vGs(kNGauss * 10, 0.0f);
    if (CopyToHost(out.alphaMaxDeviceAddr, alpha) != ACL_SUCCESS ||
        CopyToHost(out.gradAbsDeviceAddr, grad) != ACL_SUCCESS ||
        CopyToHost(res.vGsDeviceAddr, vGs) != ACL_SUCCESS) {
        return false;
    }
    LOG_PRINT("both: alphaMax[0]=%f alphaMax[1]=%f gradAbsX=%f gradAbsY=%f\n",
              alpha[0], alpha[1], grad[0], grad[kNGauss]);
    if (!(alpha[0] > 1e-4f && alpha[0] <= 0.999f + 1e-6f)) return false;
    if (!Near(alpha[1], 0.0f, 0.0f)) return false;
    if (!(grad[0] > 1e-4f) || !(grad[kNGauss] > 1e-4f)) return false;
    if (!Near(grad[1], 0.0f, 0.0f) || !Near(grad[kNGauss + 1], 0.0f, 0.0f)) return false;
    // Single contributing pixel: vGs position grad == signed copy of |grad|.
    if (!Near(vGs[0], -grad[0], 1e-3f) || !Near(vGs[1], -grad[kNGauss], 1e-3f)) return false;
    for (int i = 0; i < 10; ++i) {
        if (!std::isfinite(vGs[10 + i])) return false;
    }
    for (int i = 0; i < 10; ++i) {
        if (!Near(vGs[10 + i], 0.0f, 1e-6f)) return false;  // gaussian 1 not rendered
    }
    return true;
}

bool CheckUntouchedGradOnly(const SignalOutputs& out, float gradExpected) {
    std::vector<float> grad(2 * kNGauss, 0.0f);
    if (CopyToHost(out.gradAbsDeviceAddr, grad) != ACL_SUCCESS) return false;
    for (int i = 0; i < 2 * kNGauss; ++i) {
        if (!Near(grad[i], gradExpected, 0.0f)) {
            LOG_PRINT("gradAbs[%d]=%f expected untouched %f\n", i, grad[i], gradExpected);
            return false;
        }
    }
    return true;
}

bool CheckUntouchedAlphaOnly(const SignalOutputs& out, float alphaExpected) {
    std::vector<float> alpha(kNGauss, 0.0f);
    if (CopyToHost(out.alphaMaxDeviceAddr, alpha) != ACL_SUCCESS) return false;
    for (int i = 0; i < kNGauss; ++i) {
        if (!Near(alpha[i], alphaExpected, 0.0f)) {
            LOG_PRINT("alphaMax[%d]=%f expected untouched %f\n", i, alpha[i], alphaExpected);
            return false;
        }
    }
    return true;
}

bool CheckUntouched(const SignalOutputs& out, float alphaExpected, float gradExpected) {
    std::vector<float> alpha(kNGauss, 0.0f);
    std::vector<float> grad(2 * kNGauss, 0.0f);
    if (CopyToHost(out.alphaMaxDeviceAddr, alpha) != ACL_SUCCESS ||
        CopyToHost(out.gradAbsDeviceAddr, grad) != ACL_SUCCESS) {
        return false;
    }
    for (int i = 0; i < kNGauss; ++i) {
        if (!Near(alpha[i], alphaExpected, 0.0f)) {
            LOG_PRINT("alphaMax[%d]=%f expected untouched %f\n", i, alpha[i], alphaExpected);
            return false;
        }
    }
    for (int i = 0; i < 2 * kNGauss; ++i) {
        if (!Near(grad[i], gradExpected, 0.0f)) {
            LOG_PRINT("gradAbs[%d]=%f expected untouched %f\n", i, grad[i], gradExpected);
            return false;
        }
    }
    return true;
}

// Overwrite the scene's gs rows and per-pixel forward log-transmittance in
// place, so the threshold/clip cases can reuse the same schedule and tensors.
int UpdateScene(InputResources& res, const std::vector<float>& gsHost,
                const std::vector<float>& lastCumsumHost) {
    int ret = aclrtMemcpy(res.gsDeviceAddr, gsHost.size() * sizeof(float), gsHost.data(),
                          gsHost.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    return aclrtMemcpy(res.lastCumsumDeviceAddr, lastCumsumHost.size() * sizeof(float),
                       lastCumsumHost.data(), lastCumsumHost.size() * sizeof(float),
                       ACL_MEMCPY_HOST_TO_DEVICE);
}

} // namespace

int main() {
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    InputResources res = {};
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    int ret = ACL_SUCCESS;

    ret = Init(deviceId, &stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;

    ret = InitializeInputs(res);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ret;
    }

    // Case 1: mask=12 (both signals on).
    SignalOutputs both;
    if (CreateSignalOutputs(both, 0.0f, 0.0f) != ACL_SUCCESS) {
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ACL_ERROR_FAILURE;
    }
    ret = Execute(res, both, SF_ALPHA_MAX | SF_GRAD_ABS, stream, &workspaceAddr, &workspaceSize);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        ReleaseSignalOutputs(both);
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ret;
    }
    aclrtSynchronizeStream(stream);
    std::vector<float> vGsBoth(kNGauss * 10, 0.0f);
    CopyToHost(res.vGsDeviceAddr, vGsBoth);
    bool ok = CheckBothSignals(res, both);
    ReleaseSignalOutputs(both);
    if (workspaceAddr) { aclrtFree(workspaceAddr); workspaceAddr = nullptr; }
    workspaceSize = 0;
    if (!ok) {
        LOG_PRINT("CASE both-signals FAILED\n");
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ACL_ERROR_FAILURE;
    }
    LOG_PRINT("CASE both-signals PASSED\n");


    // Case 1b: vAlpha 非空 -> alpha 梯度路径（support_features bit4）。
    // 单高斯/单贡献像素，解析式（vColor=vDepth=1，colors=1）：
    //   va = dotp + vAlpha*T_K/(1-alpha) = 4 + A
    //   vo = va*w, vw = -o*vo
    //   vx=(c0*dx+c1*dy)*vw, vy=(c1*dx+c2*dy)*vw,
    //   vc0=0.5*vw*dx^2, vc1=vw*dx*dy, vc2=0.5*vw*dy^2,
    //   vcolor=vdepth=alpha*T_{i-1}=alpha
    {
        const float vAlphaValue = 2.0f;
        std::vector<int64_t> vAlphaShape = {kTileNum, kNPixel};
        std::vector<float> vAlphaHost(kTileNum * kNPixel, 0.0f);
        vAlphaHost[0] = vAlphaValue;
        void *vAlphaDev = nullptr;
        aclTensor *vAlphaTensor = nullptr;
        ret = CreateAclTensor(vAlphaHost, vAlphaShape, &vAlphaDev, aclDataType::ACL_FLOAT, &vAlphaTensor);
        SignalOutputs vaOut;
        bool vOk = CHECK_RET(ret == ACL_SUCCESS) && CreateSignalOutputs(vaOut, 0.0f, 0.0f) == ACL_SUCCESS;
        if (vOk) {
            ret = Execute(res, vaOut, SF_VALPHA, stream, &workspaceAddr, &workspaceSize, vAlphaTensor);
            vOk = CHECK_RET(ret == ACL_SUCCESS);
        }
        if (vOk) {
            aclrtSynchronizeStream(stream);
            std::vector<float> vGs(kNGauss * 10, 0.0f);
            CopyToHost(res.vGsDeviceAddr, vGs);
            const double dx = 1.0, dy = 0.5;
            const double c0 = 0.5, c1 = 0.0, c2 = 0.5, opacity = 0.5;
            const double w = std::exp(-0.5 * (c0 * dx * dx + 2.0 * c1 * dx * dy + c2 * dy * dy));
            const double alpha = std::min(0.999, opacity * w);
            const double tK = 1.0 - alpha;
            const double va = 4.0 + vAlphaValue * tK / (1.0 - alpha);
            const double vo = va * w;
            const double vw = -opacity * vo;
            const double expect[10] = {(c0 * dx + c1 * dy) * vw,
                                       (c1 * dx + c2 * dy) * vw,
                                       0.5 * vw * dx * dx,
                                       vw * dx * dy,
                                       0.5 * vw * dy * dy,
                                       vo,
                                       alpha,
                                       alpha,
                                       alpha,
                                       alpha};
            for (int i = 0; i < 10; ++i) {
                if (!Near(vGs[i], static_cast<float>(expect[i]), 2e-4f)) {
                    LOG_PRINT("vAlpha vGs[%d]=%f expect=%f\n", i, vGs[i], static_cast<float>(expect[i]));
                    vOk = false;
                }
            }
            for (int i = 10; i < kNGauss * 10; ++i) {
                if (!Near(vGs[i], 0.0f, 1e-6f))
                    vOk = false;
            }
        }
        ReleaseSignalOutputs(vaOut);
        if (vAlphaTensor)
            aclDestroyTensor(vAlphaTensor);
        if (vAlphaDev)
            aclrtFree(vAlphaDev);
        if (workspaceAddr) {
            aclrtFree(workspaceAddr);
            workspaceAddr = nullptr;
        }
        workspaceSize = 0;
        if (!vOk) {
            LOG_PRINT("CASE vAlpha FAILED\n");
            ReleaseInputs(res, workspaceAddr, stream, deviceId);
            return ACL_ERROR_FAILURE;
        }
        LOG_PRINT("CASE vAlpha PASSED\n");
    }

    // Case 2: mask=0 (off). Both signal buffers prefilled with sentinel 7 and
    // must stay byte-identical; vGs must match case 1.
    SignalOutputs off;
    if (CreateSignalOutputs(off, 7.0f, 7.0f) != ACL_SUCCESS) {
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ACL_ERROR_FAILURE;
    }
    ret = Execute(res, off, 0, stream, &workspaceAddr, &workspaceSize);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        ReleaseSignalOutputs(off);
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ret;
    }
    aclrtSynchronizeStream(stream);
    std::vector<float> vGsOff(kNGauss * 10, 0.0f);
    CopyToHost(res.vGsDeviceAddr, vGsOff);
    ok = CheckUntouched(off, 7.0f, 7.0f);
    for (int i = 0; i < kNGauss * 10; ++i) {
        if (!Near(vGsOff[i], vGsBoth[i], 1e-5f)) ok = false;
    }
    ReleaseSignalOutputs(off);
    if (workspaceAddr) { aclrtFree(workspaceAddr); workspaceAddr = nullptr; }
    workspaceSize = 0;
    if (!ok) {
        LOG_PRINT("CASE mask-off FAILED\n");
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ACL_ERROR_FAILURE;
    }
    LOG_PRINT("CASE mask-off PASSED\n");

    // Case 3: mask=4 (alpha only). alphaMax written, gradAbs untouched.
    SignalOutputs alphaOnly;
    if (CreateSignalOutputs(alphaOnly, 0.0f, 7.0f) != ACL_SUCCESS) {
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ACL_ERROR_FAILURE;
    }
    ret = Execute(res, alphaOnly, SF_ALPHA_MAX, stream, &workspaceAddr, &workspaceSize);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        ReleaseSignalOutputs(alphaOnly);
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ret;
    }
    aclrtSynchronizeStream(stream);
    std::vector<float> alphaOnlyHost(kNGauss, 0.0f);
    CopyToHost(alphaOnly.alphaMaxDeviceAddr, alphaOnlyHost);
    ok = (alphaOnlyHost[0] > 1e-4f) && Near(alphaOnlyHost[1], 0.0f, 0.0f) &&
         CheckUntouchedGradOnly(alphaOnly, 7.0f);
    ReleaseSignalOutputs(alphaOnly);
    if (workspaceAddr) { aclrtFree(workspaceAddr); workspaceAddr = nullptr; }
    workspaceSize = 0;
    if (!ok) {
        LOG_PRINT("CASE alpha-only FAILED\n");
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ACL_ERROR_FAILURE;
    }
    LOG_PRINT("CASE alpha-only PASSED\n");

    // Case 4: mask=8 (grad only). gradAbs written, alphaMax untouched.
    SignalOutputs gradOnly;
    if (CreateSignalOutputs(gradOnly, 7.0f, 0.0f) != ACL_SUCCESS) {
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ACL_ERROR_FAILURE;
    }
    ret = Execute(res, gradOnly, SF_GRAD_ABS, stream, &workspaceAddr, &workspaceSize);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        ReleaseSignalOutputs(gradOnly);
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ret;
    }
    aclrtSynchronizeStream(stream);
    std::vector<float> gradOnlyHost(2 * kNGauss, 0.0f);
    CopyToHost(gradOnly.gradAbsDeviceAddr, gradOnlyHost);
    ok = (gradOnlyHost[0] > 1e-4f) && (gradOnlyHost[kNGauss] > 1e-4f) &&
         Near(gradOnlyHost[1], 0.0f, 0.0f) && Near(gradOnlyHost[kNGauss + 1], 0.0f, 0.0f) &&
         CheckUntouchedAlphaOnly(gradOnly, 7.0f);
    ReleaseSignalOutputs(gradOnly);
    if (workspaceAddr) { aclrtFree(workspaceAddr); workspaceAddr = nullptr; }
    workspaceSize = 0;
    if (!ok) {
        LOG_PRINT("CASE grad-only FAILED\n");
        ReleaseInputs(res, workspaceAddr, stream, deviceId);
        return ACL_ERROR_FAILURE;
    }
    LOG_PRINT("CASE grad-only PASSED\n");

    // Case 5 (L1-3): alpha < 1/255 -> no valid coverage. Signals and vGs must
    // stay exactly zero and finite (no NaN).
    {
        std::vector<float> gsLow(2 * 10, 0.0f);
        gsLow[0] = 1.0f; gsLow[1] = 0.5f;
        gsLow[2] = 0.5f; gsLow[4] = 0.5f; gsLow[5] = 1e-4f;
        gsLow[6] = 1.0f; gsLow[7] = 1.0f; gsLow[8] = 1.0f; gsLow[9] = 1.0f;
        std::vector<float> lcZero(kTileNum * kNPixel, 0.0f);
        ret = UpdateScene(res, gsLow, lcZero);
        SignalOutputs low;
        if (!CHECK_RET(ret == ACL_SUCCESS) || CreateSignalOutputs(low, 0.0f, 0.0f) != ACL_SUCCESS) {
            ReleaseSignalOutputs(low);
            ReleaseInputs(res, workspaceAddr, stream, deviceId);
            return ACL_ERROR_FAILURE;
        }
        ret = Execute(res, low, SF_ALPHA_MAX | SF_GRAD_ABS, stream, &workspaceAddr, &workspaceSize);
        if (!CHECK_RET(ret == ACL_SUCCESS)) {
            ReleaseSignalOutputs(low);
            ReleaseInputs(res, workspaceAddr, stream, deviceId);
            return ret;
        }
        aclrtSynchronizeStream(stream);
        std::vector<float> alpha(kNGauss, 0.0f);
        std::vector<float> grad(2 * kNGauss, 0.0f);
        std::vector<float> vGs(kNGauss * 10, 0.0f);
        CopyToHost(low.alphaMaxDeviceAddr, alpha);
        CopyToHost(low.gradAbsDeviceAddr, grad);
        CopyToHost(res.vGsDeviceAddr, vGs);
        ok = true;
        for (int i = 0; i < kNGauss; ++i) {
            if (!std::isfinite(alpha[i]) || !Near(alpha[i], 0.0f, 1e-6f)) ok = false;
        }
        for (int i = 0; i < 2 * kNGauss; ++i) {
            if (!std::isfinite(grad[i]) || !Near(grad[i], 0.0f, 1e-6f)) ok = false;
        }
        for (int i = 0; i < kNGauss * 10; ++i) {
            if (!std::isfinite(vGs[i]) || !Near(vGs[i], 0.0f, 1e-6f)) ok = false;
        }
        ReleaseSignalOutputs(low);
        if (workspaceAddr) { aclrtFree(workspaceAddr); workspaceAddr = nullptr; }
        workspaceSize = 0;
        if (!ok) {
            LOG_PRINT("CASE below-threshold FAILED\n");
            ReleaseInputs(res, workspaceAddr, stream, deviceId);
            return ACL_ERROR_FAILURE;
        }
        LOG_PRINT("CASE below-threshold PASSED\n");
    }

    // Case 6 (L1-4): o*w = 1.0 > 0.999 -> alpha clipped to 0.999. Position /
    // conic / opacity grads and gradAbs are zero; alphaMax = 0.999*T; color and
    // depth grads still accumulate at = alpha*T.
    {
        std::vector<float> gsClip(2 * 10, 0.0f);
        gsClip[0] = 0.0f; gsClip[1] = 0.0f;
        gsClip[2] = 0.5f; gsClip[4] = 0.5f; gsClip[5] = 1.0f;
        gsClip[6] = 1.0f; gsClip[7] = 1.0f; gsClip[8] = 1.0f; gsClip[9] = 1.0f;
        std::vector<float> lcClip(kTileNum * kNPixel, 0.0f);
        lcClip[0] = std::log(1.0f - 0.999f);
        ret = UpdateScene(res, gsClip, lcClip);
        SignalOutputs clip;
        if (!CHECK_RET(ret == ACL_SUCCESS) || CreateSignalOutputs(clip, 0.0f, 0.0f) != ACL_SUCCESS) {
            ReleaseSignalOutputs(clip);
            ReleaseInputs(res, workspaceAddr, stream, deviceId);
            return ACL_ERROR_FAILURE;
        }
        ret = Execute(res, clip, SF_ALPHA_MAX | SF_GRAD_ABS, stream, &workspaceAddr, &workspaceSize);
        if (!CHECK_RET(ret == ACL_SUCCESS)) {
            ReleaseSignalOutputs(clip);
            ReleaseInputs(res, workspaceAddr, stream, deviceId);
            return ret;
        }
        aclrtSynchronizeStream(stream);
        std::vector<float> alpha(kNGauss, 0.0f);
        std::vector<float> grad(2 * kNGauss, 0.0f);
        std::vector<float> vGs(kNGauss * 10, 0.0f);
        CopyToHost(clip.alphaMaxDeviceAddr, alpha);
        CopyToHost(clip.gradAbsDeviceAddr, grad);
        CopyToHost(res.vGsDeviceAddr, vGs);
        ok = Near(alpha[0], 0.999f, 1e-3f) && Near(alpha[1], 0.0f, 0.0f);
        ok = ok && Near(grad[0], 0.0f, 1e-5f) && Near(grad[kNGauss], 0.0f, 1e-5f);
        for (int i = 0; i < 6; ++i) {
            if (!Near(vGs[i], 0.0f, 1e-5f)) ok = false;
        }
        for (int i = 6; i < 10; ++i) {
            if (!Near(vGs[i], 0.999f, 1e-3f)) ok = false;
        }
        for (int i = 10; i < 20; ++i) {
            if (!Near(vGs[i], 0.0f, 1e-6f)) ok = false;
        }
        ReleaseSignalOutputs(clip);
        if (workspaceAddr) { aclrtFree(workspaceAddr); workspaceAddr = nullptr; }
        workspaceSize = 0;
        if (!ok) {
            LOG_PRINT("CASE clip-boundary FAILED: alpha0=%f gradX=%f vGs=%f\n",
                      alpha[0], grad[0], vGs[6]);
            ReleaseInputs(res, workspaceAddr, stream, deviceId);
            return ACL_ERROR_FAILURE;
        }
        LOG_PRINT("CASE clip-boundary PASSED\n");
    }

    ReleaseInputs(res, workspaceAddr, stream, deviceId);
    LOG_PRINT("ALL CASES PASSED\n");
    return 0;
}
