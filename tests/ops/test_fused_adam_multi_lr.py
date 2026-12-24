# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression tests for zero-element params in fused_adam_multi_lr.

The host tiling rejects tensors with numel()==0 (e.g. params left empty after a
CBS densify/prune removes all Gaussians).  The Python optimizer/wrapper and the
C++ binding must filter or reject such tensors before they reach aclnn tiling.
"""

import pytest
import torch

try:
    import torch_npu  # noqa: F401

    _NPU_READY = torch.npu.is_available()
except Exception:  # pragma: no cover - CPU-only environments
    _NPU_READY = False

if _NPU_READY:
    import gauss_splat.gsplat_c as _C  # noqa: E402
    from gauss_splat import (  # noqa: E402
        NpuFusedAdamMultiLrOptimizer,
        fused_adam_multi_lr_step_batch,
    )

pytestmark = pytest.mark.skipif(not _NPU_READY, reason="requires NPU")


DEVICE = "npu:0"


def test_optimizer_skips_empty_params_and_matches_adam():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(8, 3, device=DEVICE, dtype=torch.float32))
    p_ref = torch.nn.Parameter(p.detach().clone())
    p_empty_nf = torch.nn.Parameter(torch.empty(0, 3, device=DEVICE, dtype=torch.float32))
    p_empty_cf = torch.nn.Parameter(torch.empty(3, 0, device=DEVICE, dtype=torch.float32))
    p_empty_none = torch.nn.Parameter(torch.empty(0, 5, device=DEVICE, dtype=torch.float32))

    lr, betas, eps, weight_decay = 1e-3, (0.9, 0.999), 1e-8, 0.01
    opt = NpuFusedAdamMultiLrOptimizer(
        [{"params": [p, p_empty_nf, p_empty_cf, p_empty_none], "lr": lr}],
        betas=betas, eps=eps, weight_decay=weight_decay,
    )
    opt_ref = torch.optim.Adam(
        [p_ref], lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
    )

    for _ in range(2):
        grad = torch.randn_like(p)
        p.grad = grad.clone()
        p_ref.grad = grad.clone()
        # Non-None but zero-element gradients: the exact crash trigger.
        p_empty_nf.grad = torch.empty_like(p_empty_nf)
        p_empty_cf.grad = torch.empty_like(p_empty_cf)
        # p_empty_none keeps grad=None and must also be skipped.

        opt.step()
        opt_ref.step()

    torch.testing.assert_close(p.cpu(), p_ref.cpu(), atol=1e-5, rtol=1e-5)
    assert not any(k is p_empty_nf for k in opt.state)
    assert not any(k is p_empty_cf for k in opt.state)
    assert not any(k is p_empty_none for k in opt.state)
    assert p_empty_nf.numel() == 0
    assert p_empty_cf.numel() == 0


def test_optimizer_with_all_empty_params_is_noop():
    p_empty = torch.nn.Parameter(torch.empty(0, 3, device=DEVICE, dtype=torch.float32))
    p_empty.grad = torch.empty_like(p_empty)
    opt = NpuFusedAdamMultiLrOptimizer([{"params": [p_empty], "lr": 1e-3}])

    opt.step()

    assert not any(k is p_empty for k in opt.state)


def test_batch_wrapper_filters_empty_tensors():
    torch.manual_seed(1)
    p = torch.randn(4, 3, device=DEVICE, dtype=torch.float32)
    grad = torch.randn_like(p)
    empty = torch.empty(0, 3, device=DEVICE, dtype=torch.float32)
    empty_grad = torch.empty_like(empty)
    lr, beta1, beta2, eps, weight_decay, step = 1e-3, 0.9, 0.999, 1e-8, 0.0, 1

    p_mixed, p_only = p.clone(), p.clone()
    m1_mixed = torch.zeros_like(p_mixed)
    v1_mixed = torch.zeros_like(p_mixed)
    m1_only = torch.zeros_like(p_only)
    v1_only = torch.zeros_like(p_only)

    fused_adam_multi_lr_step_batch(
        [empty, p_mixed], [empty_grad, grad],
        [empty, m1_mixed], [empty, v1_mixed],
        [0.5, lr], beta1, beta2, eps, weight_decay, step,
    )
    fused_adam_multi_lr_step_batch(
        [p_only], [grad], [m1_only], [v1_only],
        [lr], beta1, beta2, eps, weight_decay, step,
    )

    # Guard against a degenerate wrapper that early-returns for any batch
    # containing an empty tensor: both calls would be no-ops yet still match.
    assert torch.count_nonzero(m1_mixed) > 0
    assert torch.count_nonzero(v1_mixed) > 0
    assert not torch.equal(p_mixed, p)
    assert torch.count_nonzero(m1_only) > 0
    assert torch.count_nonzero(v1_only) > 0
    assert not torch.equal(p_only, p)

    torch.testing.assert_close(p_mixed.cpu(), p_only.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(m1_mixed.cpu(), m1_only.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(v1_mixed.cpu(), v1_only.cpu(), atol=0, rtol=0)


def test_batch_wrapper_all_empty_returns_early():
    # CPU tensors are enough: the early return must happen before touching _C.
    empty = torch.empty(0, 3, dtype=torch.float32)
    fused_adam_multi_lr_step_batch(
        [empty], [empty], [empty], [empty], [1e-3],
        0.9, 0.999, 1e-8, 0.0, 1,
    )


def test_batch_wrapper_validates_list_lengths_and_count():
    empty = torch.empty(0)
    with pytest.raises(ValueError, match="same length"):
        fused_adam_multi_lr_step_batch(
            [], [empty], [empty], [empty], [1e-3],
            0.9, 0.999, 1e-8, 0.0, 1,
        )

    with pytest.raises(ValueError, match="at most 64"):
        fused_adam_multi_lr_step_batch(
            [None] * 65, [None] * 65, [None] * 65, [None] * 65, [1e-3] * 65,
            0.9, 0.999, 1e-8, 0.0, 1,
        )


def test_cpp_binding_rejects_empty_tensor_with_clear_error():
    empty = torch.empty(3, 0, device=DEVICE, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="empty"):
        _C.fused_adam_multi_lr(
            [empty], [empty], [empty], [empty], [1e-3],
            0.9, 0.999, 1e-8, 0.0, 1,
        )


@pytest.mark.parametrize("strided_param,strided_grad", ((False, False), (False, True), (True, True)))
def test_fused_adam_accepts_strided_tensors(strided_param, strided_grad):
    source = torch.arange(24, dtype=torch.float32).reshape(4, 6) / 10
    storage = source.npu()
    view = storage[:, ::2]
    param = torch.nn.Parameter(view if strided_param else view.contiguous())
    reference = torch.nn.Parameter(source[:, ::2].contiguous())
    stride = param.stride()
    control = torch.nn.Parameter(source[:, 1::2].contiguous().npu())
    reference_control = torch.nn.Parameter(source[:, 1::2].contiguous())
    opt = NpuFusedAdamMultiLrOptimizer([param, control], lr=0.1)
    expected_opt = torch.optim.Adam([reference, reference_control], lr=0.1)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    for step in range(3):
        gradient = torch.arange(24, dtype=torch.float32).reshape(4, 6) + step + 1
        grad_view = gradient.npu()[:, ::2]
        param.grad = grad_view if strided_grad else grad_view.contiguous()
        reference.grad = gradient[:, ::2].contiguous()
        assert param.grad.is_contiguous() != strided_grad
        reference_control.grad = gradient[:, 1::2].contiguous()
        control.grad = reference_control.grad.npu()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            opt.step()
        torch.npu.current_stream().wait_stream(stream)
        expected_opt.step()

        torch.testing.assert_close(param.cpu(), reference, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(control.cpu(), reference_control, atol=2e-6, rtol=1e-5)
        actual_state = opt.state[param]
        expected_state = expected_opt.state[reference]
        assert actual_state["step"] == step + 1
        for name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(actual_state[name].cpu(), expected_state[name], atol=2e-6, rtol=3e-5)
        torch.testing.assert_close(param.grad.cpu(), reference.grad)
        assert param.stride() == stride

    torch.testing.assert_close(storage.cpu()[:, 1::2], source[:, 1::2], atol=0, rtol=0)
