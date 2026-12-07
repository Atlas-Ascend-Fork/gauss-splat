# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""L2 exception/robustness cases for calc_render_bwd_clip_last_ids signals.

These cases exercise the csrc wrapper contract directly (``gsplat_c.
calc_render_bwd_clip_last_ids``), i.e. the ``support_features`` derivation and
the alphaMax/gradAbs shape/dtype/contiguity checks, plus the disabled-signal
scratch path. They complement the positive-path ``test_calc_render_bwd_signals``
and the kernel-level gating test ``tests/kernels/test_calc_render_bwd_clip_last_ids``.
"""

import math
import unittest

import torch

from gauss_splat import gsplat_c


N_GS = 4
T = 1
P = 1024


def _raw_inputs(device='npu'):
    gs = torch.zeros((N_GS, 10), dtype=torch.float32, device=device)
    tile_coords = torch.zeros((T, 2, P), dtype=torch.float32, device=device)
    offsets = torch.tensor([1, 0, 1], dtype=torch.int64, device=device)
    gs_ids = torch.tensor([0], dtype=torch.int64, device=device)
    v_color = torch.ones((3, T, P), dtype=torch.float32, device=device)
    v_depth = torch.ones((1, T, P), dtype=torch.float32, device=device)
    last_cumsum = torch.zeros((T, P), dtype=torch.float32, device=device)
    error = torch.zeros((T, P), dtype=torch.float32, device=device)
    last_ids = torch.full((T, P), -1, dtype=torch.int32, device=device)
    return gs, tile_coords, offsets, gs_ids, v_color, v_depth, last_cumsum, error, last_ids


def _call(alpha_max, grad_abs):
    gs, tile_coords, offsets, gs_ids, v_color, v_depth, last_cumsum, error, last_ids = _raw_inputs()
    return gsplat_c.calc_render_bwd_clip_last_ids(
        v_color, v_depth, last_cumsum, error, gs, tile_coords, offsets, gs_ids,
        last_ids, None, None, alpha_max, grad_abs,
    )


def _signal_scene_inputs(device='npu'):
    """Valid one-gaussian/one-pixel scene (same geometry as the kernel test)."""
    gs = torch.zeros((N_GS, 10), dtype=torch.float32, device=device)
    gs[0, 0] = 1.0
    gs[0, 1] = 0.5
    gs[0, 2] = 0.5
    gs[0, 4] = 0.5
    gs[0, 5] = 0.5
    gs[0, 6:10] = 1.0

    coords = torch.empty((T, 2, P), dtype=torch.float32, device=device)
    coords[0, 0] = (torch.arange(P, device=device) % 32).float()
    coords[0, 1] = (torch.arange(P, device=device) // 32).float()

    offsets = torch.tensor([1, 0, 1], dtype=torch.int64, device=device)
    gs_ids = torch.tensor([0], dtype=torch.int64, device=device)
    v_color = torch.ones((3, T, P), dtype=torch.float32, device=device)
    v_depth = torch.ones((1, T, P), dtype=torch.float32, device=device)
    error = torch.zeros((T, P), dtype=torch.float32, device=device)
    last_ids = torch.full((T, P), -1, dtype=torch.int32, device=device)
    last_ids[0, 0] = 0

    dx, dy, c0, c2, opacity = 1.0, 0.5, 0.5, 0.5, 0.5
    weight = math.exp(-0.5 * (c0 * dx * dx + c2 * dy * dy))
    alpha = min(0.999, opacity * weight)
    last_cumsum = torch.zeros((T, P), dtype=torch.float32, device=device)
    last_cumsum[0, 0] = math.log(1.0 - alpha)
    return gs, coords, offsets, gs_ids, v_color, v_depth, last_cumsum, error, last_ids


def _call_scene(alpha_max, grad_abs):
    gs, coords, offsets, gs_ids, v_color, v_depth, last_cumsum, error, last_ids = \
        _signal_scene_inputs()
    return gsplat_c.calc_render_bwd_clip_last_ids(
        v_color, v_depth, last_cumsum, error, gs, coords, offsets, gs_ids,
        last_ids, None, None, alpha_max, grad_abs,
    )


class CalcRenderBwdSignalsExceptionTest(unittest.TestCase):
    def setUp(self):
        if not getattr(gsplat_c, 'use_arch35', False):
            self.skipTest('densification signals are arch35-only')
        torch.npu.set_device('npu:0')

    def test_alpha_max_wrong_shape_rejected(self):
        bad = torch.zeros((N_GS + 1,), dtype=torch.float32, device='npu')
        with self.assertRaises(RuntimeError) as ctx:
            _call(bad, None)
        self.assertIn('alphaMax must have shape [N]', str(ctx.exception))

    def test_grad_abs_wrong_shape_rejected(self):
        ok_alpha = torch.zeros((N_GS,), dtype=torch.float32, device='npu')
        bad = torch.zeros((2, N_GS + 1), dtype=torch.float32, device='npu')
        with self.assertRaises(RuntimeError) as ctx:
            _call(ok_alpha, bad)
        self.assertIn('gradAbs must have shape [2,N]', str(ctx.exception))

    def test_alpha_max_wrong_dtype_rejected(self):
        bad = torch.zeros((N_GS,), dtype=torch.float16, device='npu')
        with self.assertRaises(RuntimeError) as ctx:
            _call(bad, None)
        self.assertIn('unexpected dtype', str(ctx.exception))

    def test_grad_abs_wrong_dtype_rejected(self):
        ok_alpha = torch.zeros((N_GS,), dtype=torch.float32, device='npu')
        bad = torch.zeros((2, N_GS), dtype=torch.float16, device='npu')
        with self.assertRaises(RuntimeError) as ctx:
            _call(ok_alpha, bad)
        self.assertIn('unexpected dtype', str(ctx.exception))

    def test_alpha_max_non_contiguous_rejected(self):
        base = torch.zeros((2 * N_GS,), dtype=torch.float32, device='npu')
        strided = base[::2]
        self.assertFalse(strided.is_contiguous())
        with self.assertRaises(RuntimeError) as ctx:
            _call(strided, None)
        self.assertIn('expected contiguous tensor', str(ctx.exception))

    def test_none_signals_use_scratch_and_succeed(self):
        v_gs = _call(None, None)
        self.assertEqual(tuple(v_gs.shape), (N_GS, 10))
        self.assertTrue(torch.isfinite(v_gs).all().item())

    def test_unzeroed_second_call_accumulates_grad_abs(self):
        alpha = torch.zeros((N_GS,), dtype=torch.float32, device='npu')
        grad = torch.zeros((2, N_GS), dtype=torch.float32, device='npu')
        v_gs1 = _call_scene(alpha, grad)
        alpha1 = alpha.clone()
        grad1 = grad.clone()
        self.assertGreater(float(grad1.abs().max()), 0.0)

        # Contract: the caller zeroes the buffers before each call. Calling a
        # second time without zeroing accumulates gradAbs (atomic add) while
        # alphaMax stays a per-gaussian max; vGs is operator-cleared each call.
        v_gs2 = _call_scene(alpha, grad)
        self.assertTrue(torch.allclose(grad, grad1 * 2, rtol=1e-5, atol=1e-6))
        self.assertTrue(torch.allclose(alpha, alpha1, rtol=1e-5, atol=1e-6))
        self.assertTrue(torch.allclose(v_gs2, v_gs1, rtol=1e-5, atol=1e-6))

    def test_empty_alpha_max_with_enabled_bit_rejected(self):
        empty_alpha = torch.empty((0,), dtype=torch.float32, device='npu')
        ok_grad = torch.zeros((2, N_GS), dtype=torch.float32, device='npu')
        with self.assertRaises(RuntimeError) as ctx:
            _call(empty_alpha, ok_grad)
        self.assertIn('alphaMax must have shape [N]', str(ctx.exception))

    def test_empty_grad_abs_with_enabled_bit_rejected(self):
        ok_alpha = torch.zeros((N_GS,), dtype=torch.float32, device='npu')
        empty_grad = torch.empty((0,), dtype=torch.float32, device='npu')
        with self.assertRaises(RuntimeError) as ctx:
            _call(ok_alpha, empty_grad)
        self.assertIn('gradAbs must have shape [2,N]', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
