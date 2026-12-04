// Copyright (c) 2025 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License.

#include "OpApiCommon.h"
#include "functions.h"

#include <ATen/ATen.h>
#include <cstdint>
#include <limits>
#include <tuple>
#include <torch/torch.h>

using namespace NPU_NAME_SPACE;

namespace {

constexpr int64_t kMaxExactFp32Count = 1LL << 24;
constexpr int64_t kVectorCoreCount = 64;
constexpr int64_t kCacheLineFloats = 16;
constexpr int64_t kReductionBanks = 2;

void check_npu_fp32(const at::Tensor& value, const char* name) {
    TORCH_CHECK(torch_npu::utils::is_npu(value), name, " must be an NPU tensor");
    TORCH_CHECK(value.scalar_type() == at::kFloat, name, " must be float32");
}

void check_same_device(
    const at::Tensor& value,
    const at::Tensor& reference,
    const char* name) {
    TORCH_CHECK(
        value.device() == reference.device(),
        name,
        " must be on the same device as depth/signs");
}

int64_t checked_span_2d(
    int64_t rows,
    int64_t cols,
    int64_t row_stride,
    int64_t col_stride,
    const char* name) {
    TORCH_CHECK(row_stride >= 0 && col_stride >= 0, name, " has a nagative stride");
    TORCH_CHECK(rows > 0 && cols > 0, name, " span requires a non-empty tensor");

    int64_t span = 1;
    const auto append_extent = [&](int64_t size, int64_t stride) {
        if (size <= 1 || stride == 0) {
            return;
        }
        const int64_t extent = size - 1;
        TORCH_CHECK(
            extent <= (std::numeric_limits<int64_t>::max() - span) / stride,
            name,
            " storage span overflows int64");
        span += extent * stride;
    };

    append_extent(rows, row_stride);
    append_extent(cols, col_stride);
    return span;
}

at::Tensor storage_span_view(at::Tensor& value, int64_t span) {
    // storage_offset is absolute within the underlying Storage. as_strided
    // validates that the requested physical span stays inside the allocation.
    return value.detach().as_strided(
        {span},
        {1},
        value.storage_offset());
}

} // namespace 

std::tuple<at::Tensor, at::Tensor, at::Tensor> weight_loss_fwd(
    at::Tensor& depth,
    at::Tensor& weight,
    at::Tensor& image_loss,
    at::Tensor& ssim_loss) {
    check_npu_fp32(depth, "depth");
    check_npu_fp32(weight, "weight");
    check_npu_fp32(image_loss, "image_loss");
    check_npu_fp32(ssim_loss, "ssim_loss");
    check_same_device(weight, depth, "weight");
    check_same_device(image_loss, depth, "image_loss");
    check_same_device(ssim_loss, depth, "ssim_loss");

    TORCH_CHECK(depth.dim() == 2, "depth must have shape [H, W]");
    const int64_t height = depth.size(0);
    const int64_t width = depth.size(1);
    TORCH_CHECK(
        weight.dim() == 4 &&
        weight.size(0) == 1 && 
        weight.size(1) == height &&
        weight.size(2) == width && 
        weight.size(3) == 1,
        "weight must have shape [1, H, W, 1]" );
    TORCH_CHECK(image_loss.numel() == 1, "image_loss must contain one value");
    TORCH_CHECK(ssim_loss.numel() == 1, "ssim_loss must contain one value");
    TORCH_CHECK(
        height == 0 || 
        width <= std::numeric_limits<int64_t>::max() / height,
        "H*W overflows int64");

    const int64_t pixels = height * width;
    TORCH_CHECK(
        pixels <= kMaxExactFp32Count,
        "weight_loss supports H*W <- 2**24");

    const auto options = depth.options().dtype(at::kFloat);
    at::Tensor loss = at::empty({1}, options);
    at::Tensor signs = at::empty({height, width}, options);
    at::Tensor metadata = at::empty({3}, options);

    if (pixels == 0) {
        loss.fill_(std::numeric_limits<float>::quiet_NaN());
        metadata.fill_(std::numeric_limits<float>::quiet_NaN());
        return std::make_tuple(loss.reshape({}), signs, metadata);
    }

    const int64_t depth_h_stride = depth.stride(0);
    const int64_t depth_w_stride = depth.stride(1);
    const int64_t weight_h_stride = weight.stride(1);
    const int64_t weight_w_stride = weight.stride(2);
    const int64_t depth_span = checked_span_2d(
        height,
        width,
        depth_h_stride,
        depth_w_stride,
        "depth");
    const int64_t weight_span = checked_span_2d(
        height,
        width,
        weight_h_stride,
        weight_w_stride,
        "weight");

    at::Tensor depth_storage = storage_span_view(depth, depth_span);
    at::Tensor weight_storage = storage_span_view(weight, weight_span);
    at::Tensor image_1d = image_loss.detach().reshape({1});
    at::Tensor ssim_1d = ssim_loss.detach().reshape({1});
    at::Tensor partial = at::empty(
        {kReductionBanks * kVectorCoreCount, kCacheLineFloats},
        options);
    // EXEC_NPU_CMD forwards every argument through ConvertTypes(Ts&...), so
    // scalar arguments must be named lvalues rather than temporary values.
    double pixels_float = static_cast<double>(pixels);

    EXEC_NPU_CMD(
        aclnnWeightLossFwdKernel,

        // Inputs.
        depth_storage,
        weight_storage,
        image_1d,
        ssim_1d,
        partial,

        // Scalar ABI.
        height,
        width,
        depth_h_stride,
        depth_w_stride,
        weight_h_stride,
        weight_w_stride,
        depth_span,
        weight_span,
        pixels_float,

        // Outputs.
        loss,
        signs,
        metadata);

    return std::make_tuple(loss.reshape({}), signs, metadata);
}

at::Tensor weight_loss_bwd(
    at::Tensor& signs,
    at::Tensor& metadata,
    at::Tensor& grad_loss) {
    check_npu_fp32(signs, "signs");        
    check_npu_fp32(metadata, "metadata");        
    check_npu_fp32(grad_loss, "grad_loss");       
    check_same_device(metadata, signs, "metadata"); 
    check_same_device(grad_loss, signs, "grad_loss"); 

    TORCH_CHECK(signs.dim() == 2, "signs must have shape [H, W]");
    TORCH_CHECK(
        metadata.dim() == 1 && metadata.size(0) == 3,
        "metadata must have shape [3]");
    TORCH_CHECK(grad_loss.numel() == 1, "grad_loss must contain one value");
    TORCH_CHECK(signs.is_contiguous(), "signs must be contiguous");
    TORCH_CHECK(metadata.is_contiguous(), "metadata must be contiguous");

    const int64_t height = signs.size(0);
    const int64_t width = signs.size(1);
    TORCH_CHECK(
        height == 0 || 
        width <= std::numeric_limits<int64_t>::max() / height,
        "H*W overflows int64");
    TORCH_CHECK(
        height * width <= kMaxExactFp32Count,
        "weight_loss supports H*W <= 2**24");

    at::Tensor grad_weight = at::empty(
        {1, height, width, 1},
        signs.options().dtype(at::kFloat));
    if (height == 0 || width == 0) {
        return grad_weight;
    }

    at::Tensor grad_1d = grad_loss.detach().reshape({1});

    EXEC_NPU_CMD(
        aclnnWeightLossBwdKernel,

        // Inputs.
        signs,
        metadata,
        grad_1d,

        // Scalar ABI.
        height,
        width,

        // Output.
        grad_weight);

    return grad_weight;
}