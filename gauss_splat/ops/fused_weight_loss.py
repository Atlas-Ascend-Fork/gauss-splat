# coding=utf-8
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

import gauss_splat.gsplat_c as _C


class FusedWeightLoss(Function):
    """Autograd wrapper for the fused A5 weight-loss kernels.

    The original loss detaches depth normalization, the weight mean, reference
    loss and cap scale. Therefore this branch only produces a gradient for
    ``weight_sum``.
    """

    @staticmethod
    def forward(ctx, depth, weight_sum, image_loss, ssim_loss):
        # Keep depth/weight_sum in their original strided layouts. The C++
        # wrapper passes their physical storage spans and element strides to
        # the forward kernel without creating contiguous copies.
        weight_sum_loss, signs, metadata = \
            _C.weight_loss_fwd(
                depth, weight_sum, image_loss, ssim_loss)

        ctx.save_for_backward(signs, metadata)
        return weight_sum_loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weight_sum_loss):
        if not ctx.needs_input_grad[1]:
            return None, None, None, None

        signs, metadata = ctx.saved_tensors
        grad_weight_sum = _C.weight_loss_bwd(
            signs,
            metadata,
            grad_weight_sum_loss.contiguous(),
        )

        # depth, image_loss and ssim_loss are detached in the original
        # expression; only weight_sum receives a gradient from this loss.
        return None, grad_weight_sum, None, None


def fused_weight_loss(
    depth: torch.Tensor,
    weight_sum: torch.Tensor,
    image_loss: torch.Tensor,
    ssim_loss: torch.Tensor,
) -> torch.Tensor:
    """Return the scalar fused depth-guided weight loss.

    Expected inputs:
        depth:      FP32 NPU tensor [H, W], arbitrary nonnegative strides.
        weight_sum: FP32 NPU tensor [1, H, W, 1], arbitrary nonnegative strides.
        image_loss: scalar FP32 NPU tensor.
        ssim_loss:  scalar FP32 NPU tensor.
    """
    return FusedWeightLoss.apply(depth, weight_sum, image_loss, ssim_loss)


# Preserve the name used by the original PyTorch implementation.
weight_sum_loss = fused_weight_loss