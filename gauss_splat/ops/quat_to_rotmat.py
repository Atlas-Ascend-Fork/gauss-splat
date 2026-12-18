# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""quat -> 3x3 rotation matrix with autograd support (A5 / arch35 only).

Layout follows the repository convention: ``quat`` is channel-first wxyz with shape
``(B, 4, N)``; the rotation matrix is ``(B, 3, 3, N)`` with ``rotmat[b, i, j, n] = R[i][j]``
(row-major, ``R @ v`` acts on column vectors).

Degenerate quaternions (``norm_sq < 1e-7``, FP32) map to the identity matrix in the forward
pass and to a zero gradient in the backward pass (same semantics as the gsplat CUDA reference).

Inputs must be contiguous float32 NPU tensors; the wrapper normalizes contiguity and the
binding layer does not copy implicitly.
"""

import torch
# Deferred attribute access: A2/A3 builds can still import this module (the symbols only
# exist in the A5 build), the error surfaces when the op is actually called.
import gauss_splat.gsplat_c as _C


class QuatToRotmat(torch.autograd.Function):
    """autograd wrapper pairing ``quat_to_rotmat_fwd`` with ``quat_to_rotmat_bwd``."""

    @staticmethod
    def forward(ctx, quat: torch.Tensor) -> torch.Tensor:
        if not quat.is_contiguous():
            quat = quat.contiguous()
        rotmat = _C.quat_to_rotmat_fwd(quat)
        # backward needs the raw (un-normalized) quaternion
        ctx.save_for_backward(quat)
        return rotmat

    @staticmethod
    def backward(ctx, v_rotmat: torch.Tensor):
        (quat,) = ctx.saved_tensors
        if not quat.is_contiguous():
            quat = quat.contiguous()
        if not v_rotmat.is_contiguous():
            v_rotmat = v_rotmat.contiguous()
        v_quat = _C.quat_to_rotmat_bwd(quat, v_rotmat)
        return v_quat


quat_to_rotmat = QuatToRotmat.apply
