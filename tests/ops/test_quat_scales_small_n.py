# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression tests for issue #67 (quat_scales_to_covars NaN for small / unaligned N).

The host tiling pads the task count to FLOAT_ALIGN_NUM (8) while the GM tensors only
hold `gaussianNum` elements. The kernel must therefore clamp its I/O to the real
count, otherwise the padded lanes read past GM (garbage quats -> NaN) and the tail
copy-out spills into the neighbouring rows.

Also covers the degenerate zero quaternion, where gsplat's F.normalize semantics give
an identity rotation (covars == S^2) instead of NaN.

Scope is deliberately narrow: the kernel-level rightPadding / fast-path coverage lives in
tests/kernels/test_quat_scales_to_covars.cpp. This file only keeps what that test cannot
express through the real aclnn entry: the memory-state dependence (dirty device memory)
and run-to-run repeatability, sampled at one small N, one multi-core N and one large
unaligned N.
"""

import pytest
import torch
import torch_npu  # noqa: F401  (registers the npu device)

from gauss_splat.gsplat_c import quat_scales_to_covars

DEVICE = torch.device("npu:0")

# One small N (worst case), one multi-core N and one large unaligned N.
SMALL_N = [1, 9]
BOUNDARY_N = [8193]
TOL = 1e-5


def _reference(quat: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    rot = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)
    return rot @ torch.diag_embed(scales * scales) @ rot.transpose(1, 2)


def _run(quat: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    out = quat_scales_to_covars(
        quat.T[None].to(DEVICE).contiguous(), scales.T[None].to(DEVICE).contiguous()
    )
    return out[0].permute(2, 0, 1).cpu()


def _dirty_device_memory() -> None:
    """Leave NaN behind so any out-of-bounds read produces a visible NaN."""
    junk = torch.full((1 << 20,), float("nan"), device=DEVICE)
    torch.npu.synchronize()
    del junk


@pytest.mark.parametrize("n", SMALL_N + BOUNDARY_N)
def test_random_small_n(n):
    torch.manual_seed(n)
    quat = torch.nn.functional.normalize(torch.randn(n, 4), dim=-1)
    scales = torch.rand(n, 3) * 0.5 + 0.1

    _dirty_device_memory()
    out = _run(quat, scales)

    assert torch.isfinite(out).all(), f"N={n}: non-finite covars"
    assert torch.allclose(out, _reference(quat, scales), atol=TOL, rtol=TOL)


def test_zero_quaternion_is_identity_rotation():
    quat = torch.zeros(9, 4)
    scales = torch.rand(9, 3) * 0.5 + 0.1

    _dirty_device_memory()
    out = _run(quat, scales)

    assert torch.isfinite(out).all()
    expect = torch.diag_embed(scales * scales)
    assert torch.allclose(out, expect, atol=1e-6, rtol=1e-6)


def test_repeatable_across_memory_states():
    """The previous bug returned different values depending on leftover memory."""
    torch.manual_seed(7)
    quat = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    scales = torch.rand(3, 3) * 0.5 + 0.1
    expect = _reference(quat, scales)
    for _ in range(3):
        out = _run(quat, scales)
        assert torch.isfinite(out).all()
        assert torch.allclose(out, expect, atol=TOL, rtol=TOL)
