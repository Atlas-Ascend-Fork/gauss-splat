/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Formal kernel-level aclnn test for quat_to_rotmat_fwd / quat_to_rotmat_bwd.
//
// Structural coverage (fwd and bwd):
//   * N = 1, 7, 8, 9, 65, 1024, 8192, 8193 (tail blocks + multi-core + multi-loop)
//   * multi-batch shapes (B=4,N=9), (B=16,N=65), (B=4,N=1024)
//   * degenerate all-zero and 1e-4 quaternions (fwd identity / bwd +0.0, bitwise)
//   * near-threshold 2e-4 quaternion (must take the normalize branch)
//   * NaN / +-Inf propagation in quat and v_rotmat
//   * error paths: non-float32 dtype -> 161002, invalid shape -> 561002,
//     null pointer -> 161001
//
// Golden: inline CPU float64 implementation of the operator contract (same rules as
// operators/quat_to_rotmat/tests/st/golden.py):
//   fwd: |npu - golden| <= 1e-5 + 1e-5 * |golden|, degenerate bitwise identity,
//        non-finite values matched by value.
//   bwd: |npu - golden| <= 1e-5 * S + 1e-4 * |golden|,
//        S = max(1, ||v_rotmat||_inf) * max(1, inv_s_max), degenerate bitwise +0.0,
//        non-finite values matched by value.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_quat_to_rotmat_bwd.h"
#include "aclnn_quat_to_rotmat_fwd.h"
#include "test_utils.h"

namespace {

constexpr float kNormEpsF32 = 1e-7f;
constexpr double kFwdAtol = 1e-5;
constexpr double kFwdRtol = 1e-5;
constexpr double kBwdAtolBase = 1e-5;
constexpr double kBwdRtol = 1e-4;

constexpr int kAclnnErrParamNullptr = 161001;
constexpr int kAclnnErrParamInvalid = 161002;
constexpr int kAclnnErrInnerTiling = 561002;

constexpr int kQuatChannels = 4;
constexpr int kRotmatRows = 3;
constexpr int kRotmatCols = 3;
constexpr int kRotmatElems = 9;

// ---------------------------------------------------------------------------
// Small RAII helpers
// ---------------------------------------------------------------------------

struct TensorHolder {
    void* dev = nullptr;
    aclTensor* tensor = nullptr;

    TensorHolder() = default;
    TensorHolder(const TensorHolder&) = delete;
    TensorHolder& operator=(const TensorHolder&) = delete;
    ~TensorHolder() { Reset(); }

    void Reset()
    {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
            tensor = nullptr;
        }
        if (dev != nullptr) {
            aclrtFree(dev);
            dev = nullptr;
        }
    }
};

struct MemBlock {
    void* ptr = nullptr;

    MemBlock() = default;
    MemBlock(const MemBlock&) = delete;
    MemBlock& operator=(const MemBlock&) = delete;
    ~MemBlock()
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }

    bool Alloc(uint64_t size)
    {
        if (size == 0) {
            return true;
        }
        return aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    }
};

template <typename T>
bool MakeTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype, TensorHolder& holder)
{
    const int ret = CreateAclTensor(host, shape, &holder.dev, dtype, &holder.tensor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  CreateAclTensor failed: %d\n", ret);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Inline CPU float64 reference golden
// ---------------------------------------------------------------------------

inline size_t IdxQuat(int64_t b, int64_t n, int c, int64_t N)
{
    return static_cast<size_t>((b * kQuatChannels + c) * N + n);
}

inline size_t IdxRot(int64_t b, int64_t n, int i, int j, int64_t N)
{
    return static_cast<size_t>(((b * kRotmatRows + i) * kRotmatCols + j) * N + n);
}

struct NormCtx {
    std::vector<float> normSq;    // FP32 norm_sq, size B*N
    std::vector<uint8_t> degen;   // norm_sq < 1e-7f, size B*N
    std::vector<double> invS;     // 1/sqrt(norm_sq), 0 on degenerate lanes, size B*N
    std::vector<double> qhat;     // normalized quat, (1,0,0,0) on degenerate lanes, size 4*B*N
};

NormCtx SafeNormalize(const std::vector<float>& quat, int64_t B, int64_t N)
{
    const size_t samples = static_cast<size_t>(B) * static_cast<size_t>(N);
    NormCtx ctx;
    ctx.normSq.resize(samples);
    ctx.degen.resize(samples);
    ctx.invS.resize(samples);
    ctx.qhat.resize(samples * kQuatChannels);

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t s = static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(n);
            const float w = quat[IdxQuat(b, n, 0, N)];
            const float x = quat[IdxQuat(b, n, 1, N)];
            const float y = quat[IdxQuat(b, n, 2, N)];
            const float z = quat[IdxQuat(b, n, 3, N)];
            // FP32 accumulation in w -> x -> y -> z order (branch decision + inv_s input).
            float ns = w * w;
            ns = ns + x * x;
            ns = ns + y * y;
            ns = ns + z * z;
            ctx.normSq[s] = ns;
            const bool deg = ns < kNormEpsF32;  // strict; NaN compares false
            ctx.degen[s] = deg ? 1u : 0u;
            const double inv = deg ? 0.0 : 1.0 / std::sqrt(static_cast<double>(ns));
            ctx.invS[s] = inv;
            const double qw = static_cast<double>(w);
            const double qx = static_cast<double>(x);
            const double qy = static_cast<double>(y);
            const double qz = static_cast<double>(z);
            ctx.qhat[s * kQuatChannels + 0] = deg ? 1.0 : qw * inv;
            ctx.qhat[s * kQuatChannels + 1] = deg ? 0.0 : qx * inv;
            ctx.qhat[s * kQuatChannels + 2] = deg ? 0.0 : qy * inv;
            ctx.qhat[s * kQuatChannels + 3] = deg ? 0.0 : qz * inv;
        }
    }
    return ctx;
}

void FwdGolden(const std::vector<float>& quat, int64_t B, int64_t N, const NormCtx& ctx, std::vector<double>& rotmat)
{
    rotmat.assign(static_cast<size_t>(B) * static_cast<size_t>(N) * kRotmatElems, 0.0);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t s = static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(n);
            if (ctx.degen[s]) {
                for (int i = 0; i < kRotmatRows; ++i) {
                    for (int j = 0; j < kRotmatCols; ++j) {
                        rotmat[IdxRot(b, n, i, j, N)] = (i == j) ? 1.0 : 0.0;
                    }
                }
                continue;
            }
            const double wh = ctx.qhat[s * kQuatChannels + 0];
            const double xh = ctx.qhat[s * kQuatChannels + 1];
            const double yh = ctx.qhat[s * kQuatChannels + 2];
            const double zh = ctx.qhat[s * kQuatChannels + 3];
            rotmat[IdxRot(b, n, 0, 0, N)] = 1.0 - 2.0 * (yh * yh + zh * zh);
            rotmat[IdxRot(b, n, 0, 1, N)] = 2.0 * (xh * yh - wh * zh);
            rotmat[IdxRot(b, n, 0, 2, N)] = 2.0 * (xh * zh + wh * yh);
            rotmat[IdxRot(b, n, 1, 0, N)] = 2.0 * (xh * yh + wh * zh);
            rotmat[IdxRot(b, n, 1, 1, N)] = 1.0 - 2.0 * (xh * xh + zh * zh);
            rotmat[IdxRot(b, n, 1, 2, N)] = 2.0 * (yh * zh - wh * xh);
            rotmat[IdxRot(b, n, 2, 0, N)] = 2.0 * (xh * zh - wh * yh);
            rotmat[IdxRot(b, n, 2, 1, N)] = 2.0 * (yh * zh + wh * xh);
            rotmat[IdxRot(b, n, 2, 2, N)] = 1.0 - 2.0 * (xh * xh + yh * yh);
        }
    }
}

void BwdGolden(const std::vector<float>& quat, const std::vector<float>& vRot, int64_t B, int64_t N,
               const NormCtx& ctx, std::vector<double>& vQuat)
{
    vQuat.assign(static_cast<size_t>(B) * static_cast<size_t>(N) * kQuatChannels, 0.0);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t s = static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(n);
            if (ctx.degen[s]) {
                // Degenerate branch has priority: exact +0.0 regardless of v_rotmat.
                for (int c = 0; c < kQuatChannels; ++c) {
                    vQuat[IdxQuat(b, n, c, N)] = 0.0;
                }
                continue;
            }
            const double w = static_cast<double>(quat[IdxQuat(b, n, 0, N)]);
            const double x = static_cast<double>(quat[IdxQuat(b, n, 1, N)]);
            const double y = static_cast<double>(quat[IdxQuat(b, n, 2, N)]);
            const double z = static_cast<double>(quat[IdxQuat(b, n, 3, N)]);
            const double wh = ctx.qhat[s * kQuatChannels + 0];
            const double xh = ctx.qhat[s * kQuatChannels + 1];
            const double yh = ctx.qhat[s * kQuatChannels + 2];
            const double zh = ctx.qhat[s * kQuatChannels + 3];
            const double invS = ctx.invS[s];

            const double G00 = static_cast<double>(vRot[IdxRot(b, n, 0, 0, N)]);
            const double G01 = static_cast<double>(vRot[IdxRot(b, n, 0, 1, N)]);
            const double G02 = static_cast<double>(vRot[IdxRot(b, n, 0, 2, N)]);
            const double G10 = static_cast<double>(vRot[IdxRot(b, n, 1, 0, N)]);
            const double G11 = static_cast<double>(vRot[IdxRot(b, n, 1, 1, N)]);
            const double G12 = static_cast<double>(vRot[IdxRot(b, n, 1, 2, N)]);
            const double G20 = static_cast<double>(vRot[IdxRot(b, n, 2, 0, N)]);
            const double G21 = static_cast<double>(vRot[IdxRot(b, n, 2, 1, N)]);
            const double G22 = static_cast<double>(vRot[IdxRot(b, n, 2, 2, N)]);

            const double gW = G01 * (-2.0 * zh) + G02 * (2.0 * yh) + G10 * (2.0 * zh) + G12 * (-2.0 * xh)
                            + G20 * (-2.0 * yh) + G21 * (2.0 * xh);
            const double gX = G01 * (2.0 * yh) + G02 * (2.0 * zh) + G10 * (2.0 * yh) + G11 * (-4.0 * xh)
                            + G12 * (-2.0 * wh) + G20 * (2.0 * zh) + G21 * (2.0 * wh) + G22 * (-4.0 * xh);
            const double gY = G00 * (-4.0 * yh) + G01 * (2.0 * xh) + G02 * (2.0 * wh) + G10 * (2.0 * xh)
                            + G12 * (2.0 * zh) + G20 * (-2.0 * wh) + G21 * (2.0 * zh) + G22 * (-4.0 * yh);
            const double gZ = G00 * (-4.0 * zh) + G01 * (-2.0 * wh) + G02 * (2.0 * xh) + G10 * (2.0 * wh)
                            + G11 * (-4.0 * zh) + G12 * (2.0 * yh) + G20 * (2.0 * xh) + G21 * (2.0 * yh);

            const double qDotG = w * gW + x * gX + y * gY + z * gZ;
            const double invS3 = invS * invS * invS;

            vQuat[IdxQuat(b, n, 0, N)] = gW * invS - w * qDotG * invS3;
            vQuat[IdxQuat(b, n, 1, N)] = gX * invS - x * qDotG * invS3;
            vQuat[IdxQuat(b, n, 2, N)] = gY * invS - y * qDotG * invS3;
            vQuat[IdxQuat(b, n, 3, N)] = gZ * invS - z * qDotG * invS3;
        }
    }
}

double BwdScaleS(const std::vector<float>& vRot, int64_t B, int64_t N, const NormCtx& ctx)
{
    const size_t samples = static_cast<size_t>(B) * static_cast<size_t>(N);
    double invSMax = 1.0;
    bool anyFiniteNs = false;
    for (size_t s = 0; s < samples; ++s) {
        const double ns = static_cast<double>(ctx.normSq[s]);
        if (!std::isfinite(ns)) {
            continue;
        }
        const double v = 1.0 / std::sqrt(std::max(ns, 1e-7));
        if (!anyFiniteNs || v > invSMax) {
            invSMax = v;
        }
        anyFiniteNs = true;
    }
    if (!anyFiniteNs) {
        invSMax = 1.0;
    }
    double gMax = 0.0;
    for (size_t i = 0; i < vRot.size(); ++i) {
        const double a = std::fabs(static_cast<double>(vRot[i]));
        if (std::isfinite(a) && a > gMax) {
            gMax = a;
        }
    }
    return std::max(1.0, gMax) * std::max(1.0, invSMax);
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------

struct CompareResult {
    bool passed = true;
    int64_t failures = 0;
    int64_t checked = 0;
    int64_t degen = 0;
    int64_t nonfinite = 0;
    double maxAbs = 0.0;
    std::vector<std::string> details;

    void Fail(const std::string& msg)
    {
        ++failures;
        if (details.size() < 10) {
            details.push_back(msg);
        }
    }
};

inline bool BitsEqual(float a, float b)
{
    uint32_t ua = 0;
    uint32_t ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

inline bool NonFiniteMatches(double gold, double act)
{
    if (std::isnan(gold)) {
        return std::isnan(act);
    }
    if (std::isinf(gold)) {
        return std::isinf(act) && (std::signbit(gold) == std::signbit(act));
    }
    return false;
}

void CompareElement(double gold, float act, double atol, double rtol, CompareResult& res)
{
    const double a = static_cast<double>(act);
    if (!std::isfinite(gold)) {
        ++res.nonfinite;
        if (!NonFiniteMatches(gold, a)) {
            res.Fail("nonfinite mismatch: golden=" + std::to_string(gold) + " actual=" + std::to_string(a));
        }
        return;
    }
    ++res.checked;
    const double diff = std::fabs(a - gold);
    const double tol = atol + rtol * std::fabs(gold);
    if (diff > res.maxAbs) {
        res.maxAbs = diff;
    }
    if (!(diff <= tol)) {
        res.Fail("tolerance fail: golden=" + std::to_string(gold) + " actual=" + std::to_string(a)
                 + " diff=" + std::to_string(diff) + " tol=" + std::to_string(tol));
    }
}

CompareResult CompareFwd(const std::vector<float>& act, const std::vector<double>& gold, const NormCtx& ctx,
                         int64_t B, int64_t N, double atol, double rtol)
{
    CompareResult res;
    static const float kIdentity[kRotmatElems] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t s = static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(n);
            if (ctx.degen[s]) {
                ++res.degen;
                for (int e = 0; e < kRotmatElems; ++e) {
                    const size_t idx = IdxRot(b, n, e / kRotmatCols, e % kRotmatCols, N);
                    if (!BitsEqual(act[idx], kIdentity[e])) {
                        res.Fail("degenerate bitwise mismatch at (b=" + std::to_string(b)
                                 + ",n=" + std::to_string(n) + ",e=" + std::to_string(e) + ")");
                    }
                }
                continue;
            }
            for (int e = 0; e < kRotmatElems; ++e) {
                const size_t idx = IdxRot(b, n, e / kRotmatCols, e % kRotmatCols, N);
                CompareElement(gold[idx], act[idx], atol, rtol, res);
            }
        }
    }
    res.passed = (res.failures == 0);
    return res;
}

CompareResult CompareBwd(const std::vector<float>& act, const std::vector<double>& gold, const NormCtx& ctx,
                         int64_t B, int64_t N, double atol, double rtol)
{
    CompareResult res;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t s = static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(n);
            if (ctx.degen[s]) {
                ++res.degen;
                for (int c = 0; c < kQuatChannels; ++c) {
                    if (!BitsEqual(act[IdxQuat(b, n, c, N)], 0.0f)) {
                        res.Fail("degenerate bitwise mismatch at (b=" + std::to_string(b)
                                 + ",n=" + std::to_string(n) + ",c=" + std::to_string(c) + ")");
                    }
                }
                continue;
            }
            for (int c = 0; c < kQuatChannels; ++c) {
                const size_t idx = IdxQuat(b, n, c, N);
                CompareElement(gold[idx], act[idx], atol, rtol, res);
            }
        }
    }
    res.passed = (res.failures == 0);
    return res;
}

void LogCompare(const char* tag, const CompareResult& res)
{
    LOG_PRINT("  %s failures=%lld checked=%lld deg=%lld nonfinite=%lld maxAbs=%.3e\n", tag,
              static_cast<long long>(res.failures), static_cast<long long>(res.checked),
              static_cast<long long>(res.degen), static_cast<long long>(res.nonfinite), res.maxAbs);
    for (const auto& d : res.details) {
        LOG_PRINT("    %s\n", d.c_str());
    }
}

// ---------------------------------------------------------------------------
// Data helpers
// ---------------------------------------------------------------------------

void FillRandom(std::vector<float>& data, uint64_t seed, float scale = 1.0f)
{
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : data) {
        v = dist(rng) * scale;
    }
}

void FillConst(std::vector<float>& data, float value)
{
    std::fill(data.begin(), data.end(), value);
}

void SetSample(std::vector<float>& quat, int64_t N, int64_t b, int64_t n, float w, float x, float y, float z)
{
    quat[IdxQuat(b, n, 0, N)] = w;
    quat[IdxQuat(b, n, 1, N)] = x;
    quat[IdxQuat(b, n, 2, N)] = y;
    quat[IdxQuat(b, n, 3, N)] = z;
}

// ---------------------------------------------------------------------------
// NPU execution helpers
// ---------------------------------------------------------------------------

bool RunFwdCase(int64_t B, int64_t N, const std::vector<float>& quat, const char* tag, aclrtStream stream)
{
    const std::vector<int64_t> qShape = {B, kQuatChannels, N};
    const std::vector<int64_t> oShape = {B, kRotmatRows, kRotmatCols, N};
    const size_t outElems = static_cast<size_t>(B) * static_cast<size_t>(N) * kRotmatElems;

    TensorHolder qT;
    TensorHolder oT;
    MemBlock ws;
    std::vector<float> outHost(outElems, 0.0f);

    if (!MakeTensor(quat, qShape, ACL_FLOAT, qT) || !MakeTensor(outHost, oShape, ACL_FLOAT, oT)) {
        LOG_PRINT("[%s] tensor creation failed\n", tag);
        return false;
    }

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnQuatToRotmatFwdGetWorkspaceSize(qT.tensor, oT.tensor, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] GetWorkspaceSize failed: %d\n", tag, static_cast<int>(ret));
        return false;
    }
    if (!ws.Alloc(wsSize)) {
        LOG_PRINT("[%s] workspace alloc failed\n", tag);
        return false;
    }
    ret = aclnnQuatToRotmatFwd(ws.ptr, wsSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] aclnn execute failed: %d\n", tag, static_cast<int>(ret));
        return false;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] synchronize failed: %d\n", tag, static_cast<int>(ret));
        return false;
    }
    ret = aclrtMemcpy(outHost.data(), outElems * sizeof(float), oT.dev, outElems * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] D2H copy failed: %d\n", tag, static_cast<int>(ret));
        return false;
    }

    const NormCtx ctx = SafeNormalize(quat, B, N);
    std::vector<double> gold;
    FwdGolden(quat, B, N, ctx, gold);
    const CompareResult res = CompareFwd(outHost, gold, ctx, B, N, kFwdAtol, kFwdRtol);
    LogCompare("compare:", res);
    LOG_PRINT("[%s] %s\n", tag, res.passed ? "PASS" : "FAIL");
    return res.passed;
}

bool RunBwdCase(int64_t B, int64_t N, const std::vector<float>& quat, const std::vector<float>& vRot,
                const char* tag, aclrtStream stream)
{
    const std::vector<int64_t> qShape = {B, kQuatChannels, N};
    const std::vector<int64_t> vShape = {B, kRotmatRows, kRotmatCols, N};
    const size_t outElems = static_cast<size_t>(B) * static_cast<size_t>(N) * kQuatChannels;

    TensorHolder qT;
    TensorHolder vT;
    TensorHolder oT;
    MemBlock ws;
    std::vector<float> outHost(outElems, 0.0f);

    if (!MakeTensor(quat, qShape, ACL_FLOAT, qT) || !MakeTensor(vRot, vShape, ACL_FLOAT, vT)
        || !MakeTensor(outHost, qShape, ACL_FLOAT, oT)) {
        LOG_PRINT("[%s] tensor creation failed\n", tag);
        return false;
    }

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnQuatToRotmatBwdGetWorkspaceSize(qT.tensor, vT.tensor, oT.tensor, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] GetWorkspaceSize failed: %d\n", tag, static_cast<int>(ret));
        return false;
    }
    if (!ws.Alloc(wsSize)) {
        LOG_PRINT("[%s] workspace alloc failed\n", tag);
        return false;
    }
    ret = aclnnQuatToRotmatBwd(ws.ptr, wsSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] aclnn execute failed: %d\n", tag, static_cast<int>(ret));
        return false;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] synchronize failed: %d\n", tag, static_cast<int>(ret));
        return false;
    }
    ret = aclrtMemcpy(outHost.data(), outElems * sizeof(float), oT.dev, outElems * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] D2H copy failed: %d\n", tag, static_cast<int>(ret));
        return false;
    }

    const NormCtx ctx = SafeNormalize(quat, B, N);
    std::vector<double> gold;
    BwdGolden(quat, vRot, B, N, ctx, gold);
    const double S = BwdScaleS(vRot, B, N, ctx);
    const double atol = kBwdAtolBase * S;
    const CompareResult res = CompareBwd(outHost, gold, ctx, B, N, atol, kBwdRtol);
    LOG_PRINT("  S=%.6g atol=%.6g\n", S, atol);
    LogCompare("compare:", res);
    LOG_PRINT("[%s] %s\n", tag, res.passed ? "PASS" : "FAIL");
    return res.passed;
}

// ---------------------------------------------------------------------------
// Error-path helpers
// ---------------------------------------------------------------------------

bool ExpectFwdError(const char* tag, const aclTensor* quat, const aclTensor* out, int expected)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    const aclnnStatus ret = aclnnQuatToRotmatFwdGetWorkspaceSize(quat, out, &wsSize, &executor);
    const int actual = static_cast<int>(ret);
    const bool pass = (actual == expected);
    LOG_PRINT("[%s] expected=%d actual=%d -> %s\n", tag, expected, actual, pass ? "PASS" : "FAIL");
    return pass;
}

bool ExpectBwdError(const char* tag, const aclTensor* quat, const aclTensor* vRot, const aclTensor* out,
                    int expected)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    const aclnnStatus ret = aclnnQuatToRotmatBwdGetWorkspaceSize(quat, vRot, out, &wsSize, &executor);
    const int actual = static_cast<int>(ret);
    const bool pass = (actual == expected);
    LOG_PRINT("[%s] expected=%d actual=%d -> %s\n", tag, expected, actual, pass ? "PASS" : "FAIL");
    return pass;
}

// ---------------------------------------------------------------------------
// Test cases
// ---------------------------------------------------------------------------

}  // namespace

int main()
{
    LOG_PRINT("=== quat_to_rotmat kernel tests (aclnn direct) ===\n");

    aclrtStream stream = nullptr;
    if (Init(0, &stream) != ACL_SUCCESS) {
        LOG_PRINT("ACL init failed\n");
        return 2;
    }

    int total = 0;
    int failed = 0;
    auto check = [&](bool ok) {
        ++total;
        if (!ok) {
            ++failed;
        }
    };

    const int64_t ns[] = {1, 7, 8, 9, 65, 1024, 8192, 8193};

    // ---------------- Forward functional cases ----------------
    LOG_PRINT("\n--- Forward functional ---\n");
    for (int64_t n : ns) {
        std::vector<float> quat(static_cast<size_t>(4 * n));
        FillRandom(quat, static_cast<uint64_t>(100 + n));
        char tag[64];
        std::snprintf(tag, sizeof(tag), "fwd-random-N=%lld", static_cast<long long>(n));
        check(RunFwdCase(1, n, quat, tag, stream));
    }
    {
        const int64_t bList[] = {4, 16, 4};
        const int64_t nList[] = {9, 65, 1024};
        for (int i = 0; i < 3; ++i) {
            const int64_t B = bList[i];
            const int64_t N = nList[i];
            std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
            FillRandom(quat, static_cast<uint64_t>(200 + i));
            char tag[64];
            std::snprintf(tag, sizeof(tag), "fwd-batch-B=%lld,N=%lld", static_cast<long long>(B),
                          static_cast<long long>(N));
            check(RunFwdCase(B, N, quat, tag, stream));
        }
    }
    {
        std::vector<float> quat(static_cast<size_t>(2) * 4 * 9, 0.0f);
        check(RunFwdCase(2, 9, quat, "fwd-degenerate-zero", stream));
    }
    {
        std::vector<float> quat(static_cast<size_t>(2) * 4 * 11, 1e-4f);
        check(RunFwdCase(2, 11, quat, "fwd-degenerate-1e-4", stream));
    }
    {
        const int64_t B = 2;
        const int64_t N = 8;
        std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
        FillRandom(quat, 301);
        SetSample(quat, N, 0, 0, 0.0f, 0.0f, 0.0f, 0.0f);
        SetSample(quat, N, 0, 2, 1e-4f, 1e-4f, 1e-4f, 1e-4f);
        SetSample(quat, N, 0, 4, -1e-4f, -1e-4f, -1e-4f, -1e-4f);
        SetSample(quat, N, 1, 1, 0.0f, 0.0f, 0.0f, 0.0f);
        check(RunFwdCase(B, N, quat, "fwd-mixed-degenerate", stream));
    }
    {
        std::vector<float> quat(static_cast<size_t>(2) * 4 * 5, 2e-4f);
        check(RunFwdCase(2, 5, quat, "fwd-near-threshold-2e-4", stream));
    }
    {
        std::vector<float> quat(4, 0.5f);
        check(RunFwdCase(1, 1, quat, "fwd-anchor-120deg", stream));
    }
    {
        const int64_t B = 2;
        const int64_t N = 4;
        const float nanv = std::numeric_limits<float>::quiet_NaN();
        const float infv = std::numeric_limits<float>::infinity();
        std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
        FillRandom(quat, 401);
        quat[IdxQuat(0, 1, 0, N)] = nanv;    // single NaN in w
        quat[IdxQuat(0, 2, 0, N)] = infv;    // single +Inf in w
        quat[IdxQuat(0, 3, 0, N)] = -infv;   // single -Inf in w
        for (int c = 0; c < 4; ++c) {
            quat[IdxQuat(1, 0, c, N)] = infv;   // all +Inf
            quat[IdxQuat(1, 1, c, N)] = nanv;   // all NaN
            quat[IdxQuat(1, 2, c, N)] = -infv;  // all -Inf
        }
        check(RunFwdCase(B, N, quat, "fwd-nan-inf-propagation", stream));
    }

    // ---------------- Backward functional cases ----------------
    LOG_PRINT("\n--- Backward functional ---\n");
    for (int64_t n : ns) {
        std::vector<float> quat(static_cast<size_t>(4 * n));
        std::vector<float> vRot(static_cast<size_t>(9 * n));
        FillRandom(quat, static_cast<uint64_t>(500 + n));
        FillRandom(vRot, static_cast<uint64_t>(600 + n));
        char tag[64];
        std::snprintf(tag, sizeof(tag), "bwd-random-N=%lld", static_cast<long long>(n));
        check(RunBwdCase(1, n, quat, vRot, tag, stream));
    }
    {
        const int64_t bList[] = {4, 16, 4};
        const int64_t nList[] = {9, 65, 1024};
        for (int i = 0; i < 3; ++i) {
            const int64_t B = bList[i];
            const int64_t N = nList[i];
            std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
            std::vector<float> vRot(static_cast<size_t>(B) * 9 * N);
            FillRandom(quat, static_cast<uint64_t>(700 + i));
            FillRandom(vRot, static_cast<uint64_t>(800 + i));
            char tag[64];
            std::snprintf(tag, sizeof(tag), "bwd-batch-B=%lld,N=%lld", static_cast<long long>(B),
                          static_cast<long long>(N));
            check(RunBwdCase(B, N, quat, vRot, tag, stream));
        }
    }
    {
        std::vector<float> quat(static_cast<size_t>(2) * 4 * 9, 0.0f);
        std::vector<float> vRot(static_cast<size_t>(2) * 9 * 9);
        FillRandom(vRot, 901);
        check(RunBwdCase(2, 9, quat, vRot, "bwd-degenerate-zero", stream));
    }
    {
        std::vector<float> quat(static_cast<size_t>(2) * 4 * 11, 1e-4f);
        std::vector<float> vRot(static_cast<size_t>(2) * 9 * 11);
        FillRandom(vRot, 902);
        const float nanv = std::numeric_limits<float>::quiet_NaN();
        const float infv = std::numeric_limits<float>::infinity();
        vRot[IdxRot(0, 1, 0, 0, 11)] = nanv;
        vRot[IdxRot(0, 2, 1, 2, 11)] = infv;
        vRot[IdxRot(1, 3, 2, 1, 11)] = -infv;
        check(RunBwdCase(2, 11, quat, vRot, "bwd-degenerate-1e-4-priority", stream));
    }
    {
        const int64_t B = 2;
        const int64_t N = 6;
        std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
        std::vector<float> vRot(static_cast<size_t>(B) * 9 * N);
        FillRandom(quat, 903);
        FillRandom(vRot, 904);
        SetSample(quat, N, 0, 0, 0.0f, 0.0f, 0.0f, 0.0f);
        SetSample(quat, N, 0, 2, 1e-4f, 1e-4f, 1e-4f, 1e-4f);
        SetSample(quat, N, 1, 4, -1e-4f, -1e-4f, -1e-4f, -1e-4f);
        check(RunBwdCase(B, N, quat, vRot, "bwd-mixed-degenerate", stream));
    }
    {
        std::vector<float> quat(static_cast<size_t>(2) * 4 * 5, 2e-4f);
        std::vector<float> vRot(static_cast<size_t>(2) * 9 * 5);
        FillRandom(vRot, 905);
        check(RunBwdCase(2, 5, quat, vRot, "bwd-near-threshold-2e-4", stream));
    }
    {
        const int64_t B = 2;
        const int64_t N = 4;
        const float nanv = std::numeric_limits<float>::quiet_NaN();
        const float infv = std::numeric_limits<float>::infinity();
        std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
        std::vector<float> vRot(static_cast<size_t>(B) * 9 * N);
        FillRandom(quat, 906);
        FillRandom(vRot, 907);
        quat[IdxQuat(0, 1, 0, N)] = nanv;
        quat[IdxQuat(0, 2, 0, N)] = infv;
        quat[IdxQuat(0, 3, 0, N)] = -infv;
        for (int c = 0; c < 4; ++c) {
            quat[IdxQuat(1, 0, c, N)] = infv;
            quat[IdxQuat(1, 1, c, N)] = nanv;
            quat[IdxQuat(1, 2, c, N)] = -infv;
        }
        check(RunBwdCase(B, N, quat, vRot, "bwd-nan-inf-quat-propagation", stream));
    }
    {
        const int64_t B = 2;
        const int64_t N = 5;
        std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
        std::vector<float> vRot(static_cast<size_t>(B) * 9 * N);
        FillRandom(quat, 908);
        FillRandom(vRot, 909);
        SetSample(quat, N, 0, 0, 0.5f, 0.5f, 0.5f, 0.5f);
        vRot[IdxRot(0, 0, 0, 0, N)] = std::numeric_limits<float>::quiet_NaN();
        check(RunBwdCase(B, N, quat, vRot, "bwd-nan-vrotmat-propagation", stream));
    }
    {
        const int64_t B = 2;
        const int64_t N = 7;
        std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
        std::vector<float> vRot(static_cast<size_t>(B) * 9 * N, 0.0f);
        FillRandom(quat, 910);
        check(RunBwdCase(B, N, quat, vRot, "bwd-zero-grad", stream));
    }
    {
        const int64_t B = 2;
        const int64_t N = 17;
        std::vector<float> quat(static_cast<size_t>(B) * 4 * N);
        std::vector<float> vRot(static_cast<size_t>(B) * 9 * N);
        FillRandom(quat, 911);
        FillRandom(vRot, 912, 100.0f);
        check(RunBwdCase(B, N, quat, vRot, "bwd-large-grad", stream));
    }
    {
        std::vector<float> quat(4, 0.5f);
        std::vector<float> vRot(9);
        FillRandom(vRot, 913);
        check(RunBwdCase(1, 1, quat, vRot, "bwd-anchor-120deg", stream));
    }

    // ---------------- Error paths ----------------
    LOG_PRINT("\n--- Error paths ---\n");
    {
        // fwd: quat dtype float16 -> 161002
        TensorHolder qT;
        TensorHolder oT;
        std::vector<uint16_t> q16(static_cast<size_t>(2) * 4 * 5, 0);
        std::vector<float> out(static_cast<size_t>(2) * 9 * 5, 0.0f);
        bool ok = MakeTensor(q16, {2, 4, 5}, ACL_FLOAT16, qT) && MakeTensor(out, {2, 3, 3, 5}, ACL_FLOAT, oT);
        check(ok && ExpectFwdError("fwd-error-dtype-float16", qT.tensor, oT.tensor, kAclnnErrParamInvalid));
    }
    {
        // fwd: quat channel != 4 -> 561002
        TensorHolder qT;
        TensorHolder oT;
        std::vector<float> q(static_cast<size_t>(2) * 3 * 5, 0.0f);
        std::vector<float> out(static_cast<size_t>(2) * 9 * 5, 0.0f);
        bool ok = MakeTensor(q, {2, 3, 5}, ACL_FLOAT, qT) && MakeTensor(out, {2, 3, 3, 5}, ACL_FLOAT, oT);
        check(ok && ExpectFwdError("fwd-error-shape-channel", qT.tensor, oT.tensor, kAclnnErrInnerTiling));
    }
    {
        // fwd: output descriptor shape mismatch -> 561002
        TensorHolder qT;
        TensorHolder oT;
        std::vector<float> q(static_cast<size_t>(2) * 4 * 5, 0.0f);
        std::vector<float> out(static_cast<size_t>(2) * 9 * 6, 0.0f);
        bool ok = MakeTensor(q, {2, 4, 5}, ACL_FLOAT, qT) && MakeTensor(out, {2, 3, 3, 6}, ACL_FLOAT, oT);
        check(ok && ExpectFwdError("fwd-error-output-shape", qT.tensor, oT.tensor, kAclnnErrInnerTiling));
    }
    {
        // fwd: nullptr input -> 161001
        TensorHolder oT;
        std::vector<float> out(static_cast<size_t>(2) * 9 * 5, 0.0f);
        bool ok = MakeTensor(out, {2, 3, 3, 5}, ACL_FLOAT, oT);
        check(ok && ExpectFwdError("fwd-error-null-input", nullptr, oT.tensor, kAclnnErrParamNullptr));
    }
    {
        // bwd: v_rotmat dtype float16 -> 161002
        TensorHolder qT;
        TensorHolder vT;
        TensorHolder oT;
        std::vector<float> q(static_cast<size_t>(2) * 4 * 5, 0.0f);
        std::vector<uint16_t> v16(static_cast<size_t>(2) * 9 * 5, 0);
        std::vector<float> out(static_cast<size_t>(2) * 4 * 5, 0.0f);
        bool ok = MakeTensor(q, {2, 4, 5}, ACL_FLOAT, qT) && MakeTensor(v16, {2, 3, 3, 5}, ACL_FLOAT16, vT)
                  && MakeTensor(out, {2, 4, 5}, ACL_FLOAT, oT);
        check(ok && ExpectBwdError("bwd-error-dtype-float16", qT.tensor, vT.tensor, oT.tensor, kAclnnErrParamInvalid));
    }
    {
        // bwd: B/N mismatch between quat and v_rotmat -> 561002
        TensorHolder qT;
        TensorHolder vT;
        TensorHolder oT;
        std::vector<float> q(static_cast<size_t>(2) * 4 * 5, 0.0f);
        std::vector<float> v(static_cast<size_t>(2) * 9 * 6, 0.0f);
        std::vector<float> out(static_cast<size_t>(2) * 4 * 5, 0.0f);
        bool ok = MakeTensor(q, {2, 4, 5}, ACL_FLOAT, qT) && MakeTensor(v, {2, 3, 3, 6}, ACL_FLOAT, vT)
                  && MakeTensor(out, {2, 4, 5}, ACL_FLOAT, oT);
        check(ok && ExpectBwdError("bwd-error-shape-bn-mismatch", qT.tensor, vT.tensor, oT.tensor,
                                   kAclnnErrInnerTiling));
    }
    {
        // bwd: quat channel != 4 -> 561002
        TensorHolder qT;
        TensorHolder vT;
        TensorHolder oT;
        std::vector<float> q(static_cast<size_t>(2) * 3 * 5, 0.0f);
        std::vector<float> v(static_cast<size_t>(2) * 9 * 5, 0.0f);
        std::vector<float> out(static_cast<size_t>(2) * 4 * 5, 0.0f);
        bool ok = MakeTensor(q, {2, 3, 5}, ACL_FLOAT, qT) && MakeTensor(v, {2, 3, 3, 5}, ACL_FLOAT, vT)
                  && MakeTensor(out, {2, 4, 5}, ACL_FLOAT, oT);
        check(ok && ExpectBwdError("bwd-error-shape-channel", qT.tensor, vT.tensor, oT.tensor,
                                   kAclnnErrInnerTiling));
    }
    {
        // bwd: output descriptor shape mismatch -> 561002
        TensorHolder qT;
        TensorHolder vT;
        TensorHolder oT;
        std::vector<float> q(static_cast<size_t>(2) * 4 * 5, 0.0f);
        std::vector<float> v(static_cast<size_t>(2) * 9 * 5, 0.0f);
        std::vector<float> out(static_cast<size_t>(2) * 4 * 6, 0.0f);
        bool ok = MakeTensor(q, {2, 4, 5}, ACL_FLOAT, qT) && MakeTensor(v, {2, 3, 3, 5}, ACL_FLOAT, vT)
                  && MakeTensor(out, {2, 4, 6}, ACL_FLOAT, oT);
        check(ok && ExpectBwdError("bwd-error-output-shape", qT.tensor, vT.tensor, oT.tensor,
                                   kAclnnErrInnerTiling));
    }
    {
        // bwd: nullptr v_rotmat -> 161001
        TensorHolder qT;
        TensorHolder oT;
        std::vector<float> q(static_cast<size_t>(2) * 4 * 5, 0.0f);
        std::vector<float> out(static_cast<size_t>(2) * 4 * 5, 0.0f);
        bool ok = MakeTensor(q, {2, 4, 5}, ACL_FLOAT, qT) && MakeTensor(out, {2, 4, 5}, ACL_FLOAT, oT);
        check(ok && ExpectBwdError("bwd-error-null-vrotmat", qT.tensor, nullptr, oT.tensor, kAclnnErrParamNullptr));
    }

    CleanupResources(0, stream);

    LOG_PRINT("\n========================================\n");
    LOG_PRINT("SUMMARY: total=%d passed=%d failed=%d\n", total, total - failed, failed);
    LOG_PRINT("RESULT: %s\n", failed == 0 ? "ALL QUAT_TO_ROTMAT TESTS PASSED" : "SOME TESTS FAILED");
    LOG_PRINT("========================================\n");
    return failed == 0 ? 0 : 1;
}
