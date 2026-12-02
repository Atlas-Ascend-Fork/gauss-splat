/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Regression test for issue #67: quat_scales_to_covars must be finite and must match
// the reference R*S^2*R^T for every gaussian count, including the small-N path where
// the host pads the task count to FLOAT_ALIGN_NUM (8).
//
// Structural coverage (one process, one binary):
//   * N=1     single core, the whole padded block is tail (rightPadding=7)
//   * N=7     single core, tail rightPadding=1
//   * N=8     single core, tailNum=0 (aligned fast path)
//   * N=9     multi-core, tail rightPadding=7
//   * N=8192  multi-core, multi-loop, aligned fast path
//   * N=8193  multi-core, multi-loop, tail rightPadding=7
//   * zero quaternion (N=9): identity-rotation parity on the tail path
//
// rightPadding=1 with multiple loops is intentionally not enumerated: the tail code
// does not branch on the loop count, and padding size is covered by N=7 (pad=1) and
// N=9/8193 (pad=7).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_quat_scales_to_covars.h"
#include "test_utils.h"

namespace {

constexpr float kTol = 1e-5f;

struct TensorResources {
    void *quatDeviceAddr = nullptr;
    void *scalesDeviceAddr = nullptr;
    void *covarsDeviceAddr = nullptr;

    aclTensor *quatTensor = nullptr;
    aclTensor *scalesTensor = nullptr;
    aclTensor *covarsTensor = nullptr;
};

// RAII guard: every exit path (including all failure returns) releases the device
// tensors, workspace, stream and ACL, so one failing case cannot poison the rest of
// the process.
struct CaseGuard {
    TensorResources &res;
    void *&workspace;
    aclrtStream &stream;
    bool &aclReady;

    ~CaseGuard()
    {
        if (res.quatTensor)
            aclDestroyTensor(res.quatTensor);
        if (res.scalesTensor)
            aclDestroyTensor(res.scalesTensor);
        if (res.covarsTensor)
            aclDestroyTensor(res.covarsTensor);
        res.quatTensor = nullptr;
        res.scalesTensor = nullptr;
        res.covarsTensor = nullptr;

        if (res.quatDeviceAddr)
            aclrtFree(res.quatDeviceAddr);
        if (res.scalesDeviceAddr)
            aclrtFree(res.scalesDeviceAddr);
        if (res.covarsDeviceAddr)
            aclrtFree(res.covarsDeviceAddr);
        res.quatDeviceAddr = nullptr;
        res.scalesDeviceAddr = nullptr;
        res.covarsDeviceAddr = nullptr;

        if (workspace) {
            aclrtFree(workspace);
            workspace = nullptr;
        }
        if (stream) {
            aclrtDestroyStream(stream);
            stream = nullptr;
        }
        if (aclReady) {
            aclrtResetDevice(0);
            aclFinalize();
            aclReady = false;
        }
    }
};

void FillInputs(int64_t n, std::vector<float> &quat, std::vector<float> &scales)
{
    for (int64_t i = 0; i < n; ++i) {
        // Build already-normalized quaternions from a unit axis and a half angle, so
        // this helper never divides by a possibly-zero norm. The axis itself is
        // |(sin(phi)cos(theta), sin(phi)sin(theta), cos(phi))| == 1 by construction.
        const float idx = static_cast<float>(i);
        const float theta = 0.37f * idx;
        const float phi = 0.53f + 0.11f * idx;
        const float sin_phi = std::sin(phi);
        const float axis_x = sin_phi * std::cos(theta);
        const float axis_y = sin_phi * std::sin(theta);
        const float axis_z = std::cos(phi);
        const float half_angle = 0.20f + 0.13f * idx;
        const float sin_half = std::sin(half_angle);
        quat[i] = std::cos(half_angle);
        quat[n + i] = sin_half * axis_x;
        quat[2 * n + i] = sin_half * axis_y;
        quat[3 * n + i] = sin_half * axis_z;

        scales[i] = 0.05f + 0.01f * static_cast<float>(i % 7);
        scales[n + i] = 0.08f + 0.02f * static_cast<float>(i % 5);
        scales[2 * n + i] = 0.11f + 0.03f * static_cast<float>(i % 3);
    }
}

// CPU reference: covars = R * S^2 * R^T (wxyz quaternion, normalized input).
void RefCovars(int64_t n, const std::vector<float> &quat, const std::vector<float> &scales, std::vector<float> &ref)
{
    for (int64_t i = 0; i < n; ++i) {
        const float w = quat[i];
        const float x = quat[n + i];
        const float y = quat[2 * n + i];
        const float z = quat[3 * n + i];
        const float r[9] = {
            1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - w * z),        2.0f * (x * z + w * y),
            2.0f * (x * y + w * z),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - w * x),
            2.0f * (x * z - w * y),        2.0f * (y * z + w * x),        1.0f - 2.0f * (x * x + y * y)};
        const float s[3] = {scales[i], scales[n + i], scales[2 * n + i]};
        const float s2[3] = {s[0] * s[0], s[1] * s[1], s[2] * s[2]};
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                float acc = 0.0f;
                for (int k = 0; k < 3; ++k) {
                    acc += r[row * 3 + k] * s2[k] * r[col * 3 + k];
                }
                ref[(row * 3 + col) * n + i] = acc;
            }
        }
    }
}

bool RunCase(int64_t n, bool zeroQuat, const char *tag)
{
    TensorResources res;
    aclrtStream stream = nullptr;
    void *workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    bool aclReady = false;
    CaseGuard guard{res, workspaceAddr, stream, aclReady};

    if (Init(0, &stream) != ACL_SUCCESS) {
        LOG_PRINT("[%s] N=%ld acl init failed\n", tag, n);
        return false;
    }
    aclReady = true;

    std::vector<int64_t> quatShape = {1, 4, n};
    std::vector<int64_t> scalesShape = {1, 3, n};
    std::vector<int64_t> covarsShape = {1, 3, 3, n};
    std::vector<float> quat(static_cast<size_t>(4 * n), 0.0f);
    std::vector<float> scales(static_cast<size_t>(3 * n), 0.0f);
    std::vector<float> covars(static_cast<size_t>(9 * n), -1.0f);
    FillInputs(n, quat, scales);
    if (zeroQuat) {
        std::fill(quat.begin(), quat.begin() + static_cast<size_t>(4 * n), 0.0f);
    }

    int ret = CreateAclTensor(quat, quatShape, &res.quatDeviceAddr, aclDataType::ACL_FLOAT, &res.quatTensor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] N=%ld create quat tensor failed %d\n", tag, n, ret);
        return false;
    }
    ret = CreateAclTensor(scales, scalesShape, &res.scalesDeviceAddr, aclDataType::ACL_FLOAT, &res.scalesTensor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] N=%ld create scales tensor failed %d\n", tag, n, ret);
        return false;
    }
    ret = CreateAclTensor(covars, covarsShape, &res.covarsDeviceAddr, aclDataType::ACL_FLOAT, &res.covarsTensor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] N=%ld create covars tensor failed %d\n", tag, n, ret);
        return false;
    }

    aclOpExecutor *executor = nullptr;
    ret = aclnnQuatScalesToCovarsGetWorkspaceSize(res.quatTensor, res.scalesTensor, res.covarsTensor, &workspaceSize,
                                                  &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] N=%ld GetWorkspaceSize failed %d\n", tag, n, ret);
        return false;
    }
    if (workspaceSize > 0ULL) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("[%s] N=%ld workspace alloc failed %d\n", tag, n, ret);
            return false;
        }
    }
    ret = aclnnQuatScalesToCovars(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] N=%ld aclnn call failed %d\n", tag, n, ret);
        return false;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] N=%ld synchronize failed %d\n", tag, n, ret);
        return false;
    }

    const size_t outElems = static_cast<size_t>(9 * n);
    std::vector<float> out(outElems, 0.0f);
    ret = aclrtMemcpy(out.data(), outElems * sizeof(float), res.covarsDeviceAddr, outElems * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] N=%ld copy result back failed %d\n", tag, n, ret);
        return false;
    }

    // gsplat parity: zero quaternion -> identity rotation -> covars == S^2 (diagonal).
    std::vector<float> ref(outElems, 0.0f);
    if (zeroQuat) {
        for (int64_t i = 0; i < n; ++i) {
            ref[0 * n + i] = scales[i] * scales[i];
            ref[4 * n + i] = scales[n + i] * scales[n + i];
            ref[8 * n + i] = scales[2 * n + i] * scales[2 * n + i];
        }
    } else {
        RefCovars(n, quat, scales, ref);
    }

    // Absolute error only: |covars| stays well below 1 with the scales used here, so a
    // relative denominator would be the constant 1.0f anyway. Keeping the comparison
    // division-free also keeps the static analyzer's divide-by-zero check quiet.
    float maxErr = 0.0f;
    bool finite = true;
    for (size_t k = 0; k < outElems; ++k) {
        if (!std::isfinite(out[k])) {
            finite = false;
            break;
        }
        maxErr = std::max(maxErr, std::fabs(out[k] - ref[k]));
    }

    const bool pass = finite && (maxErr <= kTol);
    LOG_PRINT("[%s] N=%ld finite=%d maxAbsErr=%.3e -> %s\n", tag, n, finite ? 1 : 0, maxErr, pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main()
{
    const std::array<int64_t, 6> cases = {1, 7, 8, 9, 8192, 8193};
    int failed = 0;
    for (const int64_t n : cases) {
        if (!RunCase(n, false, "random")) {
            ++failed;
        }
    }
    if (!RunCase(9, true, "zero-quat")) {
        ++failed;
    }

    if (failed == 0) {
        LOG_PRINT("ALL QUAT_SCALES_TO_COVARS TESTS PASSED\n");
        return 0;
    }
    LOG_PRINT("%d QUAT_SCALES_TO_COVARS TEST(S) FAILED\n", failed);
    return 1;
}
