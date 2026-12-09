# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host UT for the densification-signal preallocation switches of RastCtx."""

import unittest

import torch

from gauss_splat import gsplat_c
from gauss_splat.ops.rast_ctx import RastCtx, OutputConfig


class RastCtxSignalPreallocTest(unittest.TestCase):
    def setUp(self):
        if not getattr(gsplat_c, 'use_arch35', False):
            self.skipTest('densification signals are arch35-only')

    def test_enable_both_allocates_buffers(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(alpha_max_enable=True, grad_abs_enable=True))
        self.assertIsNotNone(ctx.alpha_max)
        self.assertIsNotNone(ctx.grad_abs)
        self.assertEqual(tuple(ctx.alpha_max.shape), (1, 1, 5))
        self.assertEqual(tuple(ctx.grad_abs.shape), (1, 1, 2, 5))
        self.assertEqual(float(ctx.alpha_max.abs().max()), 0.0)
        self.assertEqual(float(ctx.grad_abs.abs().max()), 0.0)

    def test_enable_one_at_a_time(self):
        alpha_ctx = RastCtx()
        alpha_ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(alpha_max_enable=True, grad_abs_enable=False))
        self.assertIsNotNone(alpha_ctx.alpha_max)
        self.assertIsNone(alpha_ctx.grad_abs)

        grad_ctx = RastCtx()
        grad_ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(alpha_max_enable=False, grad_abs_enable=True))
        self.assertIsNone(grad_ctx.alpha_max)
        self.assertIsNotNone(grad_ctx.grad_abs)

    def test_disable_on_fresh_ctx_leaves_buffers_none(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(alpha_max_enable=False, grad_abs_enable=False))
        self.assertIsNone(ctx.alpha_max)
        self.assertIsNone(ctx.grad_abs)

    def test_shape_change_reallocates(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(alpha_max_enable=True, grad_abs_enable=True))
        ctx.alpha_max.fill_(1.0)
        ctx.grad_abs.fill_(2.0)

        ctx.prealloc_if_need(2, 3, 7, 'cpu', OutputConfig(alpha_max_enable=True, grad_abs_enable=True))
        self.assertEqual(tuple(ctx.alpha_max.shape), (2, 3, 7))
        self.assertEqual(tuple(ctx.grad_abs.shape), (2, 3, 2, 7))
        self.assertEqual(float(ctx.alpha_max.abs().max()), 0.0)
        self.assertEqual(float(ctx.grad_abs.abs().max()), 0.0)

    def test_single_signal_uses_six_channel_v_colors(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(alpha_max_enable=True, grad_abs_enable=False))
        v_colors = ctx.outputs_for_proj_backward()[4]
        self.assertEqual(tuple(v_colors.shape), (1, 6, 5))

    def test_no_signal_uses_three_channel_v_colors(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(alpha_max_enable=False, grad_abs_enable=False))
        v_colors = ctx.outputs_for_proj_backward()[4]
        self.assertEqual(tuple(v_colors.shape), (1, 3, 5))

    def test_camera_grad_enable_allocates_camera_buffers(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 2, 5, 'cpu', OutputConfig(camera_grad_enable=True))
        vm = ctx.proj_backward_outputs["v_viewmats"]
        ks = ctx.proj_backward_outputs["v_ks"]
        self.assertIsNotNone(vm)
        self.assertIsNotNone(ks)
        self.assertEqual(tuple(vm.shape), (1, 2, 16))
        self.assertEqual(tuple(ks.shape), (1, 2, 9))
        self.assertEqual(float(vm.abs().max()), 0.0)
        self.assertEqual(float(ks.abs().max()), 0.0)

    def test_camera_grad_enable_off_leaves_camera_buffers_none(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 2, 5, 'cpu', OutputConfig(camera_grad_enable=False))
        self.assertIsNone(ctx.proj_backward_outputs["v_viewmats"])
        self.assertIsNone(ctx.proj_backward_outputs["v_ks"])

    def test_camera_grad_enable_shape_change_reallocates(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 2, 5, 'cpu', OutputConfig(camera_grad_enable=True))
        ctx.proj_backward_outputs["v_viewmats"].fill_(1.0)
        ctx.proj_backward_outputs["v_ks"].fill_(2.0)
        ctx.prealloc_if_need(2, 3, 7, 'cpu', OutputConfig(camera_grad_enable=True))
        vm = ctx.proj_backward_outputs["v_viewmats"]
        ks = ctx.proj_backward_outputs["v_ks"]
        self.assertEqual(tuple(vm.shape), (2, 3, 16))
        self.assertEqual(tuple(ks.shape), (2, 3, 9))
        self.assertEqual(float(vm.abs().max()), 0.0)
        self.assertEqual(float(ks.abs().max()), 0.0)

    def test_camera_grad_enable_toggle_on_after_off(self):
        ctx = RastCtx()
        ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(camera_grad_enable=False))
        self.assertIsNone(ctx.proj_backward_outputs["v_viewmats"])
        ctx.prealloc_if_need(1, 1, 5, 'cpu', OutputConfig(camera_grad_enable=True))
        self.assertIsNotNone(ctx.proj_backward_outputs["v_viewmats"])
        self.assertIsNotNone(ctx.proj_backward_outputs["v_ks"])


if __name__ == '__main__':
    unittest.main()
