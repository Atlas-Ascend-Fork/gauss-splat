/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// tests/kernels/test_fused_ssim_forward.cpp
//
// aclnnFusedSsimForward（arch35 / Ascend950PR）C++ 用例：直接走 aclnn 两段式接口。
//   case 1：随机图 + 无 mask（TilingKey 0），score 与 v_mu1/v_mu2/v_s12/v_s11（= ref / N）与 CPU 参考比对
//   case 2：随机图 + B1HW 浮点权重 mask（TilingKey 1），score 与 v_mu1/v_mu2/v_s12/v_s11（= ref * mask / D）与 CPU 参考比对
//   case 3：x == y + 无 mask，score ≈ 1，v_mu1 = v_mu2 ≈ 0，v_s12 = -v_s11
//   case 4~6：大宽度 tile 用例（W=300 带 mask / W=512 / W=600），覆盖 xloop>1、右边界 tile 与 interior 分支
//   case 7：非法 windowSize（偶数）→ 第一段接口返回非 0（561002）
// CPU 参考按参考公式逐像素零填充相关计算（double 累加；导数图已含 M/D 归一化）。
// 导数图含义：v_mu1 = s 对 mu1=G(x) 的导数系数；v_mu2 = s 对 mu2=G(y) 的导数系数；
// v_s12 = s 对 s12=G(x·y) 的导数系数；v_s11 = s 对 s11=G(x²) 的导数系数
// （与 s22=G(y²) 相同，实现含公共因子 2，即 2·∂s/∂s11 = 2·∂s/∂s22）。
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_ssim_forward.h"
#include "test_utils.h"

using namespace std;

namespace {

constexpr float kC1 = 1.0e-4f;
constexpr float kC2 = 9.0e-4f;
constexpr int64_t kWeightLen = 16;

struct TensorResources {
    void* xDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* weightDeviceAddr = nullptr;
    void* maskDeviceAddr = nullptr;
    void* scoreDeviceAddr = nullptr;
    void* vMu1DeviceAddr = nullptr;
    void* vMu2DeviceAddr = nullptr;
    void* vS12DeviceAddr = nullptr;
    void* vS11DeviceAddr = nullptr;

    aclTensor* xTensor = nullptr;
    aclTensor* yTensor = nullptr;
    aclTensor* weightTensor = nullptr;
    aclTensor* maskTensor = nullptr;
    aclTensor* scoreTensor = nullptr;
    aclTensor* vMu1Tensor = nullptr;
    aclTensor* vMu2Tensor = nullptr;
    aclTensor* vS12Tensor = nullptr;
    aclTensor* vS11Tensor = nullptr;

    int64_t B = 1, C = 2, H = 17, W = 65;
    int64_t windowSize = 11;
    bool hasMask = false;
    std::vector<float> xHost, yHost, maskHost, weightHost;
};

int CreateOutputs(TensorResources& r) {
    std::vector<int64_t> imgShape = {r.B, r.C, r.H, r.W};
    std::vector<int64_t> scoreShape = {1};
    std::vector<float> zeros(GetShapeSize(imgShape), 0.0f);
    std::vector<float> scoreHost(1, 0.0f);
    int ret = CreateAclTensor(scoreHost, scoreShape, &r.scoreDeviceAddr, aclDataType::ACL_FLOAT, &r.scoreTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(zeros, imgShape, &r.vMu1DeviceAddr, aclDataType::ACL_FLOAT, &r.vMu1Tensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(zeros, imgShape, &r.vMu2DeviceAddr, aclDataType::ACL_FLOAT, &r.vMu2Tensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(zeros, imgShape, &r.vS12DeviceAddr, aclDataType::ACL_FLOAT, &r.vS12Tensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(zeros, imgShape, &r.vS11DeviceAddr, aclDataType::ACL_FLOAT, &r.vS11Tensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    return ACL_SUCCESS;
}

void MakeGaussianWeight(std::vector<float>& w, int64_t windowSize) {
    w.assign(kWeightLen, 0.0f);
    double sum = 0.0;
    const int64_t r = windowSize / 2;
    for (int64_t i = 0; i < windowSize; ++i) {
        const double d = static_cast<double>(i - r);
        w[i] = static_cast<float>(std::exp(-(d * d) / (2.0 * 0.75 * 0.75)));
        sum += w[i];
    }
    for (int64_t i = 0; i < windowSize; ++i) {
        w[i] = static_cast<float>(w[i] / sum);
    }
}

// 简单确定性伪随机（LCG），避免依赖 <random>
float Lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return static_cast<float>((s >> 8) & 0xFFFFFF) / static_cast<float>(0x1000000);
}

int InitializeTensors(TensorResources& r, bool identicalImages, bool hasMask, uint32_t seed) {
    r.hasMask = hasMask;
    std::vector<int64_t> imgShape = {r.B, r.C, r.H, r.W};
    const int64_t n = GetShapeSize(imgShape);
    r.xHost.resize(n);
    r.yHost.resize(n);
    uint32_t st = seed;
    for (int64_t i = 0; i < n; ++i) {
        r.xHost[i] = Lcg(st);
        r.yHost[i] = identicalImages ? r.xHost[i] : Lcg(st);
    }
    MakeGaussianWeight(r.weightHost, r.windowSize);
    int ret = CreateAclTensor(r.xHost, imgShape, &r.xDeviceAddr, aclDataType::ACL_FLOAT, &r.xTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(r.yHost, imgShape, &r.yDeviceAddr, aclDataType::ACL_FLOAT, &r.yTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    std::vector<int64_t> weightShape = {kWeightLen};
    ret = CreateAclTensor(r.weightHost, weightShape, &r.weightDeviceAddr, aclDataType::ACL_FLOAT, &r.weightTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    if (hasMask) {
        // B1HW 浮点权重 mask
        std::vector<int64_t> maskShape = {r.B, 1, r.H, r.W};
        r.maskHost.resize(r.B * r.H * r.W);
        for (size_t i = 0; i < r.maskHost.size(); ++i) {
            r.maskHost[i] = (Lcg(st) < 0.5f) ? 0.0f : (0.25f + 0.75f * Lcg(st));
        }
        ret = CreateAclTensor(r.maskHost, maskShape, &r.maskDeviceAddr, aclDataType::ACL_FLOAT, &r.maskTensor);
        if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    }
    return CreateOutputs(r);
}

int ExecuteFusedSsimForward(TensorResources& r, aclrtStream stream, void** workspaceAddr, uint64_t* workspaceSize,
                            int64_t windowSize) {
    aclOpExecutor* executor = nullptr;
    int ret = aclnnFusedSsimForwardGetWorkspaceSize(
        r.xTensor, r.yTensor, r.weightTensor, r.hasMask ? r.maskTensor : nullptr, windowSize,
        r.scoreTensor, r.vMu1Tensor, r.vMu2Tensor, r.vS12Tensor, r.vS11Tensor,
        workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnFusedSsimForwardGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }
    if (*workspaceSize > 0ULL) {
        ret = aclrtMalloc(workspaceAddr, *workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    }
    ret = aclnnFusedSsimForward(*workspaceAddr, *workspaceSize, executor, stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnFusedSsimForward failed. ERROR: %d\n", ret);
        return ret;
    }
    return ACL_SUCCESS;
}

// CPU 参考（double 累加）
struct CpuReference {
    double score = 0.0;
    double D = 0.0;
    std::vector<double> vMu1, vMu2, vS12, vS11;
};

CpuReference ComputeReference(const TensorResources& r) {
    const int64_t K = r.windowSize;
    const int64_t rad = K / 2;
    const int64_t planes = r.B * r.C;
    const auto g = [&](int64_t t) { return static_cast<double>(r.weightHost[t]); };
    CpuReference ref;
    ref.vMu1.assign(planes * r.H * r.W, 0.0);
    ref.vMu2 = ref.vMu1;
    ref.vS12 = ref.vMu1;
    ref.vS11 = ref.vMu1;
    double sumMs = 0.0;
    double D = 0.0;
    for (int64_t p = 0; p < planes; ++p) {
        for (int64_t h = 0; h < r.H; ++h) {
            for (int64_t w = 0; w < r.W; ++w) {
                // 水平再垂直的零填充可分离滤波；sq=1 时对像素先平方再滤波（xx = G(x ⊙ x)）
                auto horiz = [&](const std::vector<float>& img, int64_t row, int64_t col, int64_t sq) {
                    double acc = 0.0;
                    for (int64_t t = 0; t < K; ++t) {
                        const int64_t cc = col + t - rad;
                        if (cc >= 0 && cc < r.W) {
                            const double px = static_cast<double>(img[(p * r.H + row) * r.W + cc]);
                            acc += g(t) * (sq ? px * px : px);
                        }
                    }
                    return acc;
                };
                auto vert = [&](const std::vector<float>& img, int64_t sq) {
                    double acc = 0.0;
                    for (int64_t t = 0; t < K; ++t) {
                        const int64_t rr = h + t - rad;
                        if (rr >= 0 && rr < r.H) {
                            acc += g(t) * horiz(img, rr, w, sq);
                        }
                    }
                    return acc;
                };
                const double u = vert(r.xHost, 0);
                const double v = vert(r.yHost, 0);
                const double xx = vert(r.xHost, 1);
                const double yy = vert(r.yHost, 1);
                // xy：水平滤波 x·y（逐像素乘积）
                double xy = 0.0;
                for (int64_t t = 0; t < K; ++t) {
                    const int64_t rr = h + t - rad;
                    if (rr < 0 || rr >= r.H) continue;
                    double acc = 0.0;
                    for (int64_t t2 = 0; t2 < K; ++t2) {
                        const int64_t cc = w + t2 - rad;
                        if (cc >= 0 && cc < r.W) {
                            const int64_t idx = (p * r.H + rr) * r.W + cc;
                            acc += g(t2) * static_cast<double>(r.xHost[idx]) * static_cast<double>(r.yHost[idx]);
                        }
                    }
                    xy += g(t) * acc;
                }
                const double A = 2.0 * u * v + kC1;
                const double B = 2.0 * (xy - u * v) + kC2;
                const double P = u * u + v * v + kC1;
                const double Q = (xx - u * u) + (yy - v * v) + kC2;
                const double s = (A * B) / (P * Q);
                const double hh = 2.0 / (P * Q);
                const double vMu1Raw = hh * (v * (B - A) - s * u * (Q - P));
                const double vMu2Raw = hh * (u * (B - A) - s * v * (Q - P));
                const double vS12Raw = hh * A;
                const double vS11Raw = -(hh * s * P);
                double M = 1.0;
                if (r.hasMask) {
                    const int64_t bIdx = (p / r.C) % r.B;
                    M = static_cast<double>(r.maskHost[(bIdx * r.H + h) * r.W + w]);
                    if (!(M >= 0.0 && M <= 3.4028234663852886e38)) {
                        M = 0.0;
                    }
                }
                const int64_t idx = (p * r.H + h) * r.W + w;
                ref.vMu1[idx] = M * vMu1Raw;
                ref.vMu2[idx] = M * vMu2Raw;
                ref.vS12[idx] = M * vS12Raw;
                ref.vS11[idx] = M * vS11Raw;
                sumMs += M * s;
                D += M;
            }
        }
    }
    ref.D = D;
    // 前向保存的导数图已含 M / D_safe 归一化（M 为 mask 权重，无 mask 时 M ≡ 1；
    // D = ΣM，D_safe = D > 0 ? D : 1，无 mask 时 D_safe = N；D = 0 时全 0）
    const double invD = (D > 0.0) ? (1.0 / D) : 0.0;
    for (int64_t i = 0; i < static_cast<int64_t>(ref.vMu1.size()); ++i) {
        ref.vMu1[i] *= invD;
        ref.vMu2[i] *= invD;
        ref.vS12[i] *= invD;
        ref.vS11[i] *= invD;
    }
    ref.score = (D > 0.0) ? (sumMs / D) : 0.0;
    return ref;
}

void CleanupResources(TensorResources& r, void* workspaceAddr, aclrtStream stream, int32_t deviceId) {
    aclTensor* tensors[] = {r.xTensor, r.yTensor, r.weightTensor, r.maskTensor, r.scoreTensor, r.vMu1Tensor,
                            r.vMu2Tensor, r.vS12Tensor, r.vS11Tensor};
    void* addrs[] = {r.xDeviceAddr, r.yDeviceAddr, r.weightDeviceAddr, r.maskDeviceAddr, r.scoreDeviceAddr,
                     r.vMu1DeviceAddr, r.vMu2DeviceAddr, r.vS12DeviceAddr, r.vS11DeviceAddr};
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); ++i) {
        if (tensors[i]) aclDestroyTensor(tensors[i]);
        if (addrs[i]) aclrtFree(addrs[i]);
    }
    if (workspaceAddr) aclrtFree(workspaceAddr);
    if (stream) aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

template <typename T>
std::vector<T> ReadBack(void* dev, size_t n) {
    std::vector<T> host(n);
    aclrtMemcpy(host.data(), n * sizeof(T), dev, n * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
    return host;
}

bool RunCase(int32_t deviceId, const char* name, bool identicalImages, bool hasMask, int64_t windowSize,
             int64_t B, int64_t C, int64_t H, int64_t W) {
    TensorResources r = {};
    r.windowSize = windowSize;
    r.B = B;
    r.C = C;
    r.H = H;
    r.W = W;
    aclrtStream stream = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    int ret = Init(deviceId, &stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("[%s] Init acl failed. ERROR: %d\n", name, ret);
        return false;
    }
    ret = InitializeTensors(r, identicalImages, hasMask, 12345u);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        CleanupResources(r, workspaceAddr, stream, deviceId);
        return false;
    }
    ret = ExecuteFusedSsimForward(r, stream, &workspaceAddr, &workspaceSize, windowSize);
    bool ok = CHECK_RET(ret == ACL_SUCCESS);
    if (ok) {
        ret = aclrtSynchronizeStream(stream);
        ok = CHECK_RET(ret == ACL_SUCCESS);
    }
    if (ok) {
        const int64_t n = r.B * r.C * r.H * r.W;
        const std::vector<float> score = ReadBack<float>(r.scoreDeviceAddr, 1);
        const std::vector<float> vMu1 = ReadBack<float>(r.vMu1DeviceAddr, n);
        const std::vector<float> vMu2 = ReadBack<float>(r.vMu2DeviceAddr, n);
        const std::vector<float> vS12 = ReadBack<float>(r.vS12DeviceAddr, n);
        const std::vector<float> vS11 = ReadBack<float>(r.vS11DeviceAddr, n);
        const CpuReference ref = ComputeReference(r);
        double maxVmu1 = 0.0, maxVmu2 = 0.0, maxVs12 = 0.0, maxVs11 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            maxVmu1 = std::max(maxVmu1, std::fabs(static_cast<double>(vMu1[i]) - ref.vMu1[i]) /
                                          (3e-3 + 3e-4 * std::fabs(ref.vMu1[i])));
            maxVmu2 = std::max(maxVmu2, std::fabs(static_cast<double>(vMu2[i]) - ref.vMu2[i]) /
                                          (3e-3 + 3e-4 * std::fabs(ref.vMu2[i])));
            maxVs12 = std::max(maxVs12, std::fabs(static_cast<double>(vS12[i]) - ref.vS12[i]) /
                                          (3e-3 + 3e-4 * std::fabs(ref.vS12[i])));
            maxVs11 = std::max(maxVs11, std::fabs(static_cast<double>(vS11[i]) - ref.vS11[i]) /
                                          (3e-3 + 3e-4 * std::fabs(ref.vS11[i])));
        }
        const double scoreErr = std::fabs(static_cast<double>(score[0]) - ref.score) / (3e-5 + 3e-4 * std::fabs(ref.score));
        ok = (scoreErr <= 1.0) && (maxVmu1 <= 1.0) && (maxVmu2 <= 1.0) && (maxVs12 <= 1.0) && (maxVs11 <= 1.0);
        LOG_PRINT("[%s] score=%.7g (ref %.7g, ratio %.3g) D=%.7g "
                  "v_mu1/v_mu2/v_s12/v_s11 max ratio=%.3g/%.3g/%.3g/%.3g -> %s\n",
                  name, score[0], ref.score, scoreErr, ref.D, maxVmu1, maxVmu2, maxVs12, maxVs11,
                  ok ? "PASS" : "FAIL");
    } else {
        LOG_PRINT("[%s] aclnn call failed. ERROR: %d\n", name, ret);
    }
    CleanupResources(r, workspaceAddr, stream, deviceId);
    return ok;
}

} // namespace

int main() {
    int32_t deviceId = 0;
    int failed = 0;
    const int total = 7;
    if (!RunCase(deviceId, "unmasked_random_K11", false, false, 11, 1, 2, 17, 65)) ++failed;
    if (!RunCase(deviceId, "masked_B1HW_K11", false, true, 11, 2, 2, 17, 65)) ++failed;
    if (!RunCase(deviceId, "unmasked_x_eq_y_K7", true, false, 7, 1, 2, 17, 65)) ++failed;
    // 大宽度 tile 用例：覆盖 xloop > 1、右边界 tile 与 interior 分支（W=600 K=15 含完整 interior tile）；
    // W=300 带 mask，同时覆盖 mask VF 的多 chunk 与右边界 padding chunk 跳过路径
    if (!RunCase(deviceId, "wide_W300_K11_masked", false, true, 11, 1, 3, 16, 300)) ++failed;
    if (!RunCase(deviceId, "wide_W512_K15", false, false, 15, 1, 2, 17, 512)) ++failed;
    if (!RunCase(deviceId, "wide_W600_K15", false, false, 15, 1, 2, 17, 600)) ++failed;

    // 非法属性：偶数 windowSize → 第一段接口返回非 0（预期 561002 ACLNN_ERR_INNER_TILING_ERROR）
    {
        TensorResources r = {};
        r.windowSize = 8;
        aclrtStream stream = nullptr;
        int ret = Init(deviceId, &stream);
        if (CHECK_RET(ret == ACL_SUCCESS) && CHECK_RET(InitializeTensors(r, false, false, 7u) == ACL_SUCCESS)) {
            uint64_t ws = 0;
            aclOpExecutor* executor = nullptr;
            ret = aclnnFusedSsimForwardGetWorkspaceSize(r.xTensor, r.yTensor, r.weightTensor, nullptr, 8,
                                                        r.scoreTensor, r.vMu1Tensor, r.vMu2Tensor, r.vS12Tensor, r.vS11Tensor,
                                                        &ws, &executor);
            const bool ok = (ret != ACL_SUCCESS);
            LOG_PRINT("[even_windowSize] GetWorkspaceSize returned %d (expected non-zero, 561002) -> %s\n", ret,
                      ok ? "PASS" : "FAIL");
            if (!ok) ++failed;
        } else {
            LOG_PRINT("[even_windowSize] setup failed\n");
            ++failed;
        }
        void* wsAddr = nullptr;
        CleanupResources(r, wsAddr, stream, deviceId);
    }
    LOG_PRINT("\n=== aclnnFusedSsimForward: %d/%d cases passed ===\n", total - failed, total);
    return failed == 0 ? 0 : 1;
}
