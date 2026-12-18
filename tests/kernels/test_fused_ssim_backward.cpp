/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can use it, redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// tests/kernels/test_fused_ssim_backward.cpp
//
// aclnnFusedSsimBackward（arch35 / Ascend950PR，新接口 x/y/weight/v_mu1/v_mu2/v_s12/v_s11/gradScore/windowSize → dx/dy）
// C++ 用例：直接走 aclnn 两段式接口。
//   导数图含义：v_mu1 = s 对 mu1=G(x) 的导数系数；v_mu2 = s 对 mu2=G(y) 的导数系数；
//   v_s12 = s 对 s12=G(x·y) 的导数系数；v_s11 = s 对 s11=G(x²) 的导数系数
//   （与 s22=G(y²) 相同，实现含公共因子 2，即 2·∂s/∂s11 = 2·∂s/∂s22）。
//   case 1：随机图 + 无 mask，前向保存的导数图 v_mu1/v_mu2/v_s12/v_s11（已含 M / D_safe 归一化：
//           M 为 mask 权重，无 mask 时 M ≡ 1；D = ΣM，D_safe = D > 0 ? D : 1）由 CPU 前向参考生成；
//           dx/dy 与 CPU 反向参考比对（D 缩放判据 |npu − golden| ≤ 3e-5/D + 3e-4·|golden|）；
//           weight[K..15] 填 NaN 垃圾值（算子只读前 K 个抽头）
//   case 2：x == y（v_mu1 = v_mu2 = 0、v_s11 = −v_s12 精确）→ dx = dy = 0 逐位精确
//   case 3：gradScore = 0 → dx = dy = 0 逐位精确（线性）
//   case 4~6：大宽度 tile 用例（W=300/512/600），覆盖 xloop>1、右边界 tile 与 interior 分支
//   case 7：非法 windowSize（偶数）→ 第一段接口返回 561002（ACLNN_ERR_INNER_TILING_ERROR）
// CPU 参考按参考公式：dx = (G(v_mu1) + y·G(v_s12) + x·G(v_s11))·grad，
// dy = (G(v_mu2) + x·G(v_s12) + y·G(v_s11))·grad（1/D_safe 已在四张导数图中），
// G 为零填充可分离高斯滤波（double 累加）。
// 构建方式与 test_fused_ssim_forward.cpp 相同（tests/kernels/build_kernel_tests.sh：链接本仓算子包
// libcust_opapi_arch35.so，-DASCEND_COMPUTE_UNI_A5）。
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_ssim_backward.h"
#include "test_utils.h"

using namespace std;

namespace {

constexpr double kC1 = 1.0e-4;
constexpr double kC2 = 9.0e-4;
constexpr int64_t kWeightLen = 16;

// CPU 前向参考（无 mask，double 累加）：按参考公式生成前向保存的导数图
// v_mu1/v_mu2/v_s12/v_s11（已乘 1/D）与 D
struct ForwardCoeff {
    std::vector<double> vMu1, vMu2, vS12, vS11;
    double D = 0.0;
};

struct TensorResources {
    void* xDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* weightDeviceAddr = nullptr;
    void* vMu1DeviceAddr = nullptr;
    void* vMu2DeviceAddr = nullptr;
    void* vS12DeviceAddr = nullptr;
    void* vS11DeviceAddr = nullptr;
    void* gradScoreDeviceAddr = nullptr;
    void* dxDeviceAddr = nullptr;
    void* dyDeviceAddr = nullptr;

    aclTensor* xTensor = nullptr;
    aclTensor* yTensor = nullptr;
    aclTensor* weightTensor = nullptr;
    aclTensor* vMu1Tensor = nullptr;
    aclTensor* vMu2Tensor = nullptr;
    aclTensor* vS12Tensor = nullptr;
    aclTensor* vS11Tensor = nullptr;
    aclTensor* gradScoreTensor = nullptr;
    aclTensor* dxTensor = nullptr;
    aclTensor* dyTensor = nullptr;

    int64_t B = 1, C = 2, H = 17, W = 65;
    int64_t windowSize = 11;
    float gradScore = 0.75f;
    std::vector<float> xHost, yHost, weightHost, vMu1Host, vMu2Host, vS12Host, vS11Host;
    double D = 0.0;  // 无 mask：D = N（用于 D 缩放判据与归一化）
    ForwardCoeff coeff;  // CPU 前向参考缓存：初始化时算一次，比对时直接复用
};

void MakeGaussianWeight(std::vector<float>& w, int64_t windowSize) {
    w.assign(kWeightLen, std::nanf(""));  // 尾部抽头垃圾值：算子只读 weight[0..K-1]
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

// 零填充可分离高斯滤波：先水平后垂直（sq = 1 时先逐像素平方）
template <typename T>
double SepFilter(const std::vector<T>& img, const std::vector<float>& g, int64_t K, int64_t planes, int64_t H, int64_t W,
                 int64_t p, int64_t h, int64_t w, bool sq) {
    const int64_t rad = K / 2;
    double acc = 0.0;
    for (int64_t t = 0; t < K; ++t) {
        const int64_t rr = h + t - rad;
        if (rr < 0 || rr >= H) continue;
        double row = 0.0;
        for (int64_t t2 = 0; t2 < K; ++t2) {
            const int64_t cc = w + t2 - rad;
            if (cc < 0 || cc >= W) continue;
            const double px = static_cast<double>(img[(p * H + rr) * W + cc]);
            row += static_cast<double>(g[t2]) * (sq ? px * px : px);
        }
        acc += static_cast<double>(g[t]) * row;
    }
    return acc;
}

ForwardCoeff ComputeForwardCoeff(const TensorResources& r) {
    const int64_t K = r.windowSize;
    const int64_t rad = K / 2;
    const int64_t planes = r.B * r.C;
    ForwardCoeff f;
    f.vMu1.assign(planes * r.H * r.W, 0.0);
    f.vMu2 = f.vMu1;
    f.vS12 = f.vMu1;
    f.vS11 = f.vMu1;
    // x*y 的逐像素乘积在 double 下构造后再走与 xx 同序的 SepFilter，
    // 保证 x == y 时 xy 与 xx 的累加顺序/舍入完全一致（v_mu1/v_mu2 精确为 0）
    std::vector<double> xyProduct(static_cast<size_t>(planes * r.H * r.W));
    for (int64_t i = 0; i < static_cast<int64_t>(xyProduct.size()); ++i) {
        xyProduct[i] = static_cast<double>(r.xHost[i]) * static_cast<double>(r.yHost[i]);
    }
    double D = 0.0;
    for (int64_t p = 0; p < planes; ++p) {
        for (int64_t h = 0; h < r.H; ++h) {
            for (int64_t w = 0; w < r.W; ++w) {
                const double u = SepFilter(r.xHost, r.weightHost, K, planes, r.H, r.W, p, h, w, false);
                const double v = SepFilter(r.yHost, r.weightHost, K, planes, r.H, r.W, p, h, w, false);
                const double xx = SepFilter(r.xHost, r.weightHost, K, planes, r.H, r.W, p, h, w, true);
                const double yy = SepFilter(r.yHost, r.weightHost, K, planes, r.H, r.W, p, h, w, true);
                // xy：对逐像素乘积 x·y 与 xx 同序滤波（同一 SepFilter 实现）
                const double xy = SepFilter(xyProduct, r.weightHost, K, planes, r.H, r.W, p, h, w, false);
                const double A = 2.0 * u * v + kC1;
                const double Bm = 2.0 * (xy - u * v) + kC2;
                const double P = u * u + v * v + kC1;
                const double Q = (xx - u * u) + (yy - v * v) + kC2;
                const double s = (A * Bm) / (P * Q);
                const double hh = 2.0 / (P * Q);
                const int64_t idx = (p * r.H + h) * r.W + w;
                f.vMu1[idx] = hh * (v * (Bm - A) - s * u * (Q - P));
                f.vMu2[idx] = hh * (u * (Bm - A) - s * v * (Q - P));
                f.vS12[idx] = hh * A;
                f.vS11[idx] = -(hh * s * P);
                D += 1.0;  // 无 mask：每个像素质量 1
            }
        }
    }
    f.D = D;
    const double invD = (D > 0.0) ? (1.0 / D) : 0.0;
    for (int64_t i = 0; i < static_cast<int64_t>(f.vMu1.size()); ++i) {
        f.vMu1[i] *= invD;
        f.vMu2[i] *= invD;
        f.vS12[i] *= invD;
        f.vS11[i] *= invD;
    }
    return f;
}

// CPU 反向参考（v_mu1/v_mu2/v_s12/v_s11 已含 1 / D_safe 归一化）：
//   dx = (G(v_mu1) + y·G(v_s12) + x·G(v_s11))·grad，
//   dy = (G(v_mu2) + x·G(v_s12) + y·G(v_s11))·grad
void ComputeBackwardReference(const TensorResources& r, const ForwardCoeff& f, std::vector<double>& dx,
                              std::vector<double>& dy) {
    const int64_t K = r.windowSize;
    const int64_t planes = r.B * r.C;
    const int64_t n = planes * r.H * r.W;
    dx.assign(n, 0.0);
    dy.assign(n, 0.0);
    const double scale = static_cast<double>(r.gradScore);
    std::vector<float> vMu1f(n), vMu2f(n), vS12f(n), vS11f(n);
    for (int64_t i = 0; i < n; ++i) {
        vMu1f[i] = static_cast<float>(f.vMu1[i]);
        vMu2f[i] = static_cast<float>(f.vMu2[i]);
        vS12f[i] = static_cast<float>(f.vS12[i]);
        vS11f[i] = static_cast<float>(f.vS11[i]);
    }
    for (int64_t p = 0; p < planes; ++p) {
        for (int64_t h = 0; h < r.H; ++h) {
            for (int64_t w = 0; w < r.W; ++w) {
                const int64_t idx = (p * r.H + h) * r.W + w;
                const double GvMu1 = SepFilter(vMu1f, r.weightHost, K, planes, r.H, r.W, p, h, w, false);
                const double GvMu2 = SepFilter(vMu2f, r.weightHost, K, planes, r.H, r.W, p, h, w, false);
                const double GvS12 = SepFilter(vS12f, r.weightHost, K, planes, r.H, r.W, p, h, w, false);
                const double GvS11 = SepFilter(vS11f, r.weightHost, K, planes, r.H, r.W, p, h, w, false);
                const double xv = static_cast<double>(r.xHost[idx]);
                const double yv = static_cast<double>(r.yHost[idx]);
                dx[idx] = (GvMu1 + yv * GvS12 + xv * GvS11) * scale;
                dy[idx] = (GvMu2 + xv * GvS12 + yv * GvS11) * scale;
            }
        }
    }
}

int CreateAclTensorZeros(const std::vector<int64_t>& shape, void** dev, aclTensor** tensor) {
    const int64_t n = GetShapeSize(shape);
    std::vector<float> zeros(n > 0 ? n : 1, 0.0f);
    return CreateAclTensor(zeros, shape, dev, aclDataType::ACL_FLOAT, tensor);
}

int InitializeTensors(TensorResources& r, bool identicalImages, float gradScore, uint32_t seed) {
    r.gradScore = gradScore;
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
    // 前向保存的导数图：由 CPU 前向参考产生（double → float32 下发，与真实调用方一致）；
    // 参考结果缓存到 r.coeff，RunCase 比对时不再重复计算
    r.coeff = ComputeForwardCoeff(r);
    const ForwardCoeff& f = r.coeff;
    r.D = f.D;
    r.vMu1Host.resize(n);
    r.vMu2Host.resize(n);
    r.vS12Host.resize(n);
    r.vS11Host.resize(n);
    for (int64_t i = 0; i < n; ++i) {
        r.vMu1Host[i] = static_cast<float>(f.vMu1[i]);
        r.vMu2Host[i] = static_cast<float>(f.vMu2[i]);
        r.vS12Host[i] = static_cast<float>(f.vS12[i]);
        r.vS11Host[i] = static_cast<float>(f.vS11[i]);
    }
    int ret = CreateAclTensor(r.xHost, imgShape, &r.xDeviceAddr, aclDataType::ACL_FLOAT, &r.xTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(r.yHost, imgShape, &r.yDeviceAddr, aclDataType::ACL_FLOAT, &r.yTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    std::vector<int64_t> weightShape = {kWeightLen};
    ret = CreateAclTensor(r.weightHost, weightShape, &r.weightDeviceAddr, aclDataType::ACL_FLOAT, &r.weightTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(r.vMu1Host, imgShape, &r.vMu1DeviceAddr, aclDataType::ACL_FLOAT, &r.vMu1Tensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(r.vMu2Host, imgShape, &r.vMu2DeviceAddr, aclDataType::ACL_FLOAT, &r.vMu2Tensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(r.vS12Host, imgShape, &r.vS12DeviceAddr, aclDataType::ACL_FLOAT, &r.vS12Tensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensor(r.vS11Host, imgShape, &r.vS11DeviceAddr, aclDataType::ACL_FLOAT, &r.vS11Tensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    // gradScore：严格 1 维 [1]，设备侧标量
    std::vector<int64_t> gradShape = {1};
    std::vector<float> gradHost(1, gradScore);
    ret = CreateAclTensor(gradHost, gradShape, &r.gradScoreDeviceAddr, aclDataType::ACL_FLOAT, &r.gradScoreTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensorZeros(imgShape, &r.dxDeviceAddr, &r.dxTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    ret = CreateAclTensorZeros(imgShape, &r.dyDeviceAddr, &r.dyTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    return ACL_SUCCESS;
}

int ExecuteFusedSsimBackward(TensorResources& r, aclrtStream stream, void** workspaceAddr, uint64_t* workspaceSize,
                             int64_t windowSize) {
    aclOpExecutor* executor = nullptr;
    int ret = aclnnFusedSsimBackwardGetWorkspaceSize(
        r.xTensor, r.yTensor, r.weightTensor, r.vMu1Tensor, r.vMu2Tensor, r.vS12Tensor, r.vS11Tensor,
        r.gradScoreTensor, windowSize, r.dxTensor, r.dyTensor, workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnFusedSsimBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }
    if (*workspaceSize > 0ULL) {
        ret = aclrtMalloc(workspaceAddr, *workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (!CHECK_RET(ret == ACL_SUCCESS)) return ret;
    }
    ret = aclnnFusedSsimBackward(*workspaceAddr, *workspaceSize, executor, stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnFusedSsimBackward failed. ERROR: %d\n", ret);
        return ret;
    }
    return ACL_SUCCESS;
}

void CleanupResources(TensorResources& r, void* workspaceAddr, aclrtStream stream, int32_t deviceId) {
    aclTensor* tensors[] = {r.xTensor,    r.yTensor,    r.weightTensor, r.vMu1Tensor,
                            r.vMu2Tensor, r.vS12Tensor, r.vS11Tensor,   r.gradScoreTensor,
                            r.dxTensor,   r.dyTensor};
    void* addrs[] = {r.xDeviceAddr,   r.yDeviceAddr,   r.weightDeviceAddr, r.vMu1DeviceAddr,
                     r.vMu2DeviceAddr, r.vS12DeviceAddr, r.vS11DeviceAddr,  r.gradScoreDeviceAddr,
                     r.dxDeviceAddr,  r.dyDeviceAddr};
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

// D 缩放判据：|npu − golden| ≤ 3e-5/D + 3e-4·|golden|；D = 0 时分母取 1
bool RunCase(int32_t deviceId, const char* name, bool identicalImages, float gradScore, int64_t windowSize,
             bool expectBitwiseZero, int64_t B, int64_t C, int64_t H, int64_t W) {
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
    ret = InitializeTensors(r, identicalImages, gradScore, 2468u);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        CleanupResources(r, workspaceAddr, stream, deviceId);
        return false;
    }
    ret = ExecuteFusedSsimBackward(r, stream, &workspaceAddr, &workspaceSize, windowSize);
    bool ok = CHECK_RET(ret == ACL_SUCCESS);
    if (ok) {
        ret = aclrtSynchronizeStream(stream);
        ok = CHECK_RET(ret == ACL_SUCCESS);
    }
    if (ok) {
        const int64_t n = r.B * r.C * r.H * r.W;
        const std::vector<float> dx = ReadBack<float>(r.dxDeviceAddr, n);
        const std::vector<float> dy = ReadBack<float>(r.dyDeviceAddr, n);
        const ForwardCoeff& f = r.coeff;
        std::vector<double> gdx, gdy;
        ComputeBackwardReference(r, f, gdx, gdy);
        const double invD = (r.D > 0.0) ? 1.0 / r.D : 1.0;
        double maxDx = 0.0, maxDy = 0.0;
        bool bitwiseZero = true;
        for (int64_t i = 0; i < n; ++i) {
            const double ddx = std::fabs(static_cast<double>(dx[i]) - gdx[i]);
            const double ddy = std::fabs(static_cast<double>(dy[i]) - gdy[i]);
            maxDx = std::max(maxDx, ddx / (3e-5 * invD + 3e-4 * std::fabs(gdx[i])));
            maxDy = std::max(maxDy, ddy / (3e-5 * invD + 3e-4 * std::fabs(gdy[i])));
            if (dx[i] != 0.0f || dy[i] != 0.0f) bitwiseZero = false;
        }
        ok = (maxDx <= 1.0) && (maxDy <= 1.0);
        if (expectBitwiseZero) {
            ok = ok && bitwiseZero;
            LOG_PRINT("[%s] D=%g grad=%g dx/dy all-zero=%s -> %s\n", name, r.D, r.gradScore, bitwiseZero ? "yes" : "NO",
                      ok ? "PASS" : "FAIL");
        } else {
            LOG_PRINT("[%s] D=%g grad=%g workspace=%lu dx/dy max ratio=%.3g/%.3g -> %s\n", name, r.D, r.gradScore,
                      static_cast<unsigned long>(workspaceSize), maxDx, maxDy, ok ? "PASS" : "FAIL");
        }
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
    // 1. 随机图（B=2）：dx/dy 与 CPU 反向参考按 D 缩放判据一致；weight 尾部为 NaN 垃圾值
    if (!RunCase(deviceId, "random_B2_K11", false, 0.75f, 11, false, 2, 2, 17, 65)) ++failed;
    // 2. x == y：v_mu1 = v_mu2 = 0、v_s11 = −v_s12 精确 → dx = dy = 0 逐位精确
    if (!RunCase(deviceId, "x_eq_y_K5", true, 1.25f, 5, true, 1, 2, 17, 65)) ++failed;
    // 3. gradScore = 0：线性 → dx = dy = 0 逐位精确
    if (!RunCase(deviceId, "zero_grad_K7", false, 0.0f, 7, true, 2, 2, 17, 65)) ++failed;
    // 4~6. 大宽度 tile 用例：覆盖 xloop > 1、右边界 tile 与 interior 分支（W=600 K=15 含完整 interior tile）
    if (!RunCase(deviceId, "wide_W300_K11", false, 0.75f, 11, false, 1, 3, 16, 300)) ++failed;
    if (!RunCase(deviceId, "wide_W512_K15", false, 0.75f, 15, false, 1, 2, 17, 512)) ++failed;
    if (!RunCase(deviceId, "wide_W600_K15", false, 0.75f, 15, false, 1, 2, 17, 600)) ++failed;

    // 7. 非法属性：偶数 windowSize → 第一段接口返回 561002（ACLNN_ERR_INNER_TILING_ERROR）
    {
        TensorResources r = {};
        r.windowSize = 8;
        aclrtStream stream = nullptr;
        int ret = Init(deviceId, &stream);
        if (CHECK_RET(ret == ACL_SUCCESS) && CHECK_RET(InitializeTensors(r, false, 0.5f, 1357u) == ACL_SUCCESS)) {
            uint64_t ws = 0;
            aclOpExecutor* executor = nullptr;
            ret = aclnnFusedSsimBackwardGetWorkspaceSize(
                r.xTensor, r.yTensor, r.weightTensor, r.vMu1Tensor, r.vMu2Tensor, r.vS12Tensor, r.vS11Tensor,
                r.gradScoreTensor, 8, r.dxTensor, r.dyTensor, &ws, &executor);
            const bool ok = (ret == 561002);
            LOG_PRINT("[even_windowSize] GetWorkspaceSize returned %d (expected 561002) -> %s\n", ret,
                      ok ? "PASS" : "FAIL");
            if (!ok) ++failed;
        } else {
            LOG_PRINT("[even_windowSize] setup failed\n");
            ++failed;
        }
        void* wsAddr = nullptr;
        CleanupResources(r, wsAddr, stream, deviceId);
    }
    LOG_PRINT("\n=== aclnnFusedSsimBackward: %d/%d cases passed ===\n", total - failed, total);
    return failed == 0 ? 0 : 1;
}
