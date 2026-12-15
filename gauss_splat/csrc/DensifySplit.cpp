/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <initializer_list>
#include <string>
#include <tuple>
#include <vector>
#include "functions.h"
#include "OpApiCommon.h"

using namespace NPU_NAME_SPACE;
using namespace std;

namespace {
constexpr int64_t kDensifySplitBlock = 896;

// Zero-element tensors may be allocated without device storage; the CANN
// aclnn entry still expects a tensor descriptor. Keep a 1-element backing
// storage and expose the empty logical view on top of it.
at::Tensor empty_with_backing(std::vector<int64_t> shape, const at::Tensor &like)
{
    at::Tensor out = at::empty(shape, like.options());
    if (out.numel() == 0 && out.data_ptr() == nullptr) {
        at::Tensor backing = at::empty({1}, like.options());
        out = backing.as_strided(shape, std::vector<int64_t>(shape.size(), 0));
    }
    return out;
}

void check_float_npu(const at::Tensor &tensor, const char *name)
{
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be NPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kFloat, name,
                ": float32 tensor expected but got a tensor with dtype: ", tensor.scalar_type());
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_shape(const at::Tensor &tensor, std::initializer_list<int64_t> expected, const char *name)
{
    TORCH_CHECK(tensor.dim() == static_cast<int64_t>(expected.size()), name, " must have rank ", expected.size(),
                " but got ", tensor.dim());
    int64_t dim = 0;
    for (const int64_t size : expected) {
        TORCH_CHECK(tensor.size(dim) == size, name, " shape mismatch at dim ", dim, ": expected ", size, " but got ",
                    tensor.size(dim));
        ++dim;
    }
}

void check_mask(const at::Tensor &mask, int64_t n, const char *name)
{
    TORCH_CHECK(torch_npu::utils::is_npu(mask), name, " must be NPU tensor");
    TORCH_CHECK(mask.scalar_type() == at::kByte, name, " must be uint8 (use mask.view(torch.uint8) for a bool mask)");
    TORCH_CHECK(mask.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(mask.numel() == n, name, " must contain n=", n, " elements but got ", mask.numel());
}
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
densify_split(at::Tensor &means, at::Tensor &quats, at::Tensor &raw_scales, at::Tensor &raw_opacity, at::Tensor &scales,
              at::Tensor &opacity, at::Tensor &dc, at::Tensor &sh, at::Tensor &features_do, at::Tensor &ro,
              at::Tensor &clone_mask, at::Tensor &split_mask, at::Tensor &noise, int64_t clones, int64_t splits,
              int64_t long_axis, int64_t edc)
{
    check_float_npu(means, "means");
    check_float_npu(quats, "quats");
    check_float_npu(raw_scales, "raw_scales");
    check_float_npu(raw_opacity, "raw_opacity");
    check_float_npu(scales, "scales");
    check_float_npu(opacity, "opacity");
    check_float_npu(dc, "dc");
    check_float_npu(sh, "sh");
    check_float_npu(features_do, "features_do");
    check_float_npu(ro, "ro");
    check_float_npu(noise, "noise");

    TORCH_CHECK(clones >= 0 && splits >= 0, "clones/splits must be non-negative");
    TORCH_CHECK(long_axis == 0 || long_axis == 1, "long_axis must be 0 or 1");
    TORCH_CHECK(edc == 0 || edc == 1, "edc must be 0 or 1");
    TORCH_CHECK(means.dim() == 2, "means must have rank 2");
    TORCH_CHECK(noise.dim() == 2, "noise must have rank 2");
    TORCH_CHECK(dc.dim() == 3, "dc must have rank 3");
    TORCH_CHECK(sh.dim() == 3, "sh must have rank 3");
    TORCH_CHECK(features_do.dim() == 3, "features_do must have rank 3");
    TORCH_CHECK(ro.dim() == 3, "ro must have rank 3");
    const int64_t n = means.size(1);
    TORCH_CHECK(n > 0, "means must contain at least one Gaussian");
    const int64_t m = clones + 2 * splits;
    const int64_t kdc = dc.size(0);
    const int64_t ksh = sh.size(0);
    const int64_t kdo = features_do.size(0);
    const int64_t kro = ro.size(0);
    const int64_t sample_cols = noise.size(1);
    const int64_t blocks = (n + kDensifySplitBlock - 1) / kDensifySplitBlock;

    check_shape(means, {3, n}, "means");
    check_shape(quats, {4, n}, "quats");
    check_shape(raw_scales, {3, n}, "raw_scales");
    check_shape(scales, {3, n}, "scales");
    check_shape(raw_opacity, {n, 1}, "raw_opacity");
    check_shape(opacity, {n, 1}, "opacity");
    check_shape(dc, {kdc, 3, n}, "dc");
    check_shape(sh, {ksh, 3, n}, "sh");
    check_shape(features_do, {kdo, 1, n}, "features_do");
    check_shape(ro, {kro, 1, n}, "ro");
    check_mask(clone_mask, n, "clone_mask");
    check_mask(split_mask, n, "split_mask");
    check_shape(noise, {3, sample_cols}, "noise");
    TORCH_CHECK(sample_cols == (long_axis == 0 ? 2 * splits : 0),
                "sample_cols must be 2*splits for ordinary split and 0 for long-axis split");

    const int64_t fdc = 3 * kdc;
    const int64_t fsh = 3 * ksh;
    const int64_t fdo = kdo;
    const int64_t fro = kro;

    at::Tensor om = empty_with_backing({3, m}, means);
    at::Tensor oq = empty_with_backing({4, m}, means);
    at::Tensor os = empty_with_backing({3, m}, means);
    at::Tensor oo = empty_with_backing({m, 1}, means);
    at::Tensor odc = empty_with_backing({kdc, 3, m}, means);
    at::Tensor osh = empty_with_backing({ksh, 3, m}, means);
    at::Tensor odo = empty_with_backing({kdo, 1, m}, means);
    at::Tensor oro = empty_with_backing({kro, 1, m}, means);

    EXEC_NPU_CMD(aclnnDensifySplit, means, quats, raw_scales, raw_opacity, scales, opacity, dc, sh, features_do, ro,
                 clone_mask, split_mask, noise, n, m, clones, splits, kdc, ksh, kdo, kro, fdc, fsh, fdo, fro, blocks,
                 long_axis, edc, sample_cols, om, oq, os, oo, odc, osh, odo, oro);
    return std::make_tuple(om, oq, os, oo, odc, osh, odo, oro);
}
