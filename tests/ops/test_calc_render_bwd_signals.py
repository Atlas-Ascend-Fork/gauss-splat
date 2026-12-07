# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""UT for the densification-signal switches of calc_render_bwd_clip_last_ids.

The C++ wrapper derives the ``support_features`` mask from whether the
``alphaMax`` / ``gradAbs`` optional outputs are present, and the kernel skips
the corresponding computation/write when a bit is off. These cases exercise
all four mask combinations through the Python ``calc_render`` wrapper:

    mask 0  : neither buffer allocated -> neither signal computed
    mask 4  : alpha_max only
    mask 8  : grad_abs only
    mask 12 : both signals
"""

import math

import acl
import torch
from torch_npu.testing.testcase import TestCase, run_tests

from gauss_splat import calc_render, get_render_schedule_cpp, gsplat_c
from gauss_splat.ops.rast_ctx import RastCtx, OutputConfig

torch.npu.set_device('npu:0')


def _inverse_cov2d(cov2_00, cov2_01, cov2_11):
    det = cov2_00 * cov2_11 - cov2_01 * cov2_01
    return cov2_11 / det, -cov2_01 / det, cov2_00 / det


def _radius(cov2_00, cov2_01, cov2_11):
    det = cov2_00 * cov2_11 - cov2_01 * cov2_01
    mid = 0.5 * (cov2_00 + cov2_11)
    lambda1 = mid + torch.sqrt((mid * mid - det).clip(min=0.1))
    return 3.0 * torch.sqrt(lambda1).ceil()


def _tile_mask(means2d, radii, width, height, tile_grid, tile_size):
    x = torch.clamp(means2d[:, 0] - radii, 0, width - 1.0)
    y = torch.clamp(means2d[:, 1] - radii, 0, height - 1.0)
    x_max = torch.clamp(means2d[:, 0] + radii, 0, width - 1.0)
    y_max = torch.clamp(means2d[:, 1] + radii, 0, height - 1.0)
    num_gs = x.shape[0]
    num_tile = tile_grid.shape[0]
    right = torch.clamp(x_max[:, None].expand(num_gs, num_tile),
                        max=(tile_grid[None, :, 1] + tile_size).expand(num_gs, num_tile))
    left = torch.clamp(x[:, None].expand(num_gs, num_tile),
                       min=tile_grid[None, :, 1].expand(num_gs, num_tile))
    upper = torch.clamp(y_max[:, None].expand(num_gs, num_tile),
                        max=(tile_grid[None, :, 0] + tile_size).expand(num_gs, num_tile))
    lower = torch.clamp(y[:, None].expand(num_gs, num_tile),
                        min=tile_grid[None, :, 0].expand(num_gs, num_tile))
    return (right > left) & (upper > lower)


@torch.no_grad()
def _sort_gaussians(mask, depths):
    mask_cpu = mask.cpu()
    depths_cpu = depths.cpu()
    tile_offsets = mask_cpu.sum(dim=0).cumsum(dim=0)
    sorted_ids = torch.zeros(int(tile_offsets[-1]), dtype=torch.int32)
    for tile in range(mask_cpu.shape[1]):
        prev = int(tile_offsets[tile - 1]) if tile > 0 else 0
        cur = int(tile_offsets[tile])
        ids = mask_cpu[:, tile].nonzero()[:, 0]
        _, local = torch.sort(depths_cpu[mask_cpu[:, tile]], stable=True)
        sorted_ids[prev:cur] = ids[local]
    return sorted_ids.to(mask.device), tile_offsets.to(mask.device)


def _build_inputs(n_gs=256, width=64, height=64, tile_size=32):
    torch.manual_seed(2026)
    device = 'npu'
    padded_w = math.ceil(width / tile_size) * tile_size
    padded_h = math.ceil(height / tile_size) * tile_size
    tile_grid = torch.stack(torch.meshgrid(
        torch.arange(0, padded_h, tile_size),
        torch.arange(0, padded_w, tile_size), indexing='ij'), dim=-1).view(-1, 2).to(device)
    pix = torch.stack(torch.meshgrid(
        torch.arange(padded_w), torch.arange(padded_h), indexing='xy'), dim=-1).to(device)
    pix_coords = pix.reshape(padded_h // tile_size, tile_size, padded_w // tile_size, tile_size, 2) \
        .permute(0, 2, 1, 3, 4).reshape(padded_h // tile_size * padded_w // tile_size,
                                        tile_size * tile_size, 2) \
        .permute(0, 2, 1).to(torch.float32).contiguous()

    means2d = torch.cat([
        torch.rand((n_gs, 1), device=device) * width,
        torch.rand((n_gs, 1), device=device) * height,
    ], dim=1)
    colors = torch.rand((n_gs, 3), device=device)
    opacities = torch.rand((n_gs,), device=device)
    cov_scale = torch.rand((n_gs, 1, 1), device=device) * 0.5 + 0.1
    cov2d = cov_scale * torch.eye(2, device=cov_scale.device)
    conics = _inverse_cov2d(cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1])
    depths = torch.rand((n_gs,), device=device) * 20
    radii = _radius(cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1])
    mask = _tile_mask(means2d, radii, width, height, tile_grid, tile_size)
    sorted_ids, tile_offsets = _sort_gaussians(mask, depths)
    counts = torch.cat([tile_offsets[:1], tile_offsets[1:] - tile_offsets[:-1]])
    vector_num, _ = acl.get_device_capability(0, 1)
    lb_sched = get_render_schedule_cpp(
        counts.cpu().to(torch.int64), vector_num).clone().detach().to(torch.int64).npu()
    loss = torch.rand((3, tile_offsets.shape[0], tile_size * tile_size), device=device)
    return {
        'means2d': means2d,
        'colors': colors,
        'opacities': opacities,
        'conics': conics,
        'depths': depths,
        'pix_coords': pix_coords,
        'lb_sched': lb_sched,
        'sorted_ids': sorted_ids.to(torch.int64),
        'loss': loss,
    }


class TestCalcRenderBwdSignals(TestCase):
    def setUp(self):
        self.inputs = _build_inputs()
        self.n_gs = self.inputs['means2d'].shape[0]

    def _run(self, allocate_alpha, allocate_grad):
        inp = self.inputs
        means2d = inp['means2d'].clone().requires_grad_()
        colors = inp['colors'].clone().requires_grad_()
        opacities = inp['opacities'].clone().requires_grad_()
        conics = tuple(c.clone().requires_grad_() for c in inp['conics'])
        depths = inp['depths'].clone().requires_grad_()

        rast_ctx = RastCtx()
        rast_ctx.prealloc_if_need(1, 1, self.n_gs, means2d.device,
                                  OutputConfig(alpha_max_enable=allocate_alpha, grad_abs_enable=allocate_grad))
        render_colors, render_depths, _ = calc_render(
            means2d.transpose(0, 1), conics[0], conics[1], conics[2],
            opacities, colors.transpose(0, 1), depths[None, :],
            inp['pix_coords'], inp['lb_sched'], inp['sorted_ids'],
            None, rast_ctx,
        )
        (render_colors * inp['loss']).sum().backward()
        return rast_ctx, means2d.grad

    def test_mask_off_keeps_signals_none(self):
        if not getattr(gsplat_c, 'use_arch35', False):
            self.skipTest('densification signals are arch35-only')
        rast_ctx, grad = self._run(False, False)
        self.assertIsNone(rast_ctx.alpha_max)
        self.assertIsNone(rast_ctx.grad_abs)
        self.assertTrue(torch.isfinite(grad).all().item())

    def test_alpha_max_only(self):
        if not getattr(gsplat_c, 'use_arch35', False):
            self.skipTest('densification signals are arch35-only')
        rast_ctx, _ = self._run(True, False)
        self.assertIsNotNone(rast_ctx.alpha_max)
        self.assertIsNone(rast_ctx.grad_abs)
        self.assertEqual(tuple(rast_ctx.alpha_max.shape), (1, 1, self.n_gs))
        self.assertGreater(float(rast_ctx.alpha_max.abs().max()), 0.0)

    def test_grad_abs_only(self):
        if not getattr(gsplat_c, 'use_arch35', False):
            self.skipTest('densification signals are arch35-only')
        rast_ctx, _ = self._run(False, True)
        self.assertIsNone(rast_ctx.alpha_max)
        self.assertIsNotNone(rast_ctx.grad_abs)
        self.assertEqual(tuple(rast_ctx.grad_abs.shape), (1, 1, 2, self.n_gs))
        self.assertGreater(float(rast_ctx.grad_abs.abs().max()), 0.0)

    def test_both_signals_match_single_bit_runs(self):
        if not getattr(gsplat_c, 'use_arch35', False):
            self.skipTest('densification signals are arch35-only')
        alpha_ctx, _ = self._run(True, False)
        grad_ctx, _ = self._run(False, True)
        both_ctx, grad_both = self._run(True, True)

        self.assertIsNotNone(both_ctx.alpha_max)
        self.assertIsNotNone(both_ctx.grad_abs)
        self.assertTrue(torch.allclose(
            both_ctx.alpha_max.detach(), alpha_ctx.alpha_max.detach(), rtol=1e-5, atol=1e-6))
        self.assertTrue(torch.allclose(
            both_ctx.grad_abs.detach(), grad_ctx.grad_abs.detach(), rtol=1e-5, atol=1e-6))

    def test_mask_off_does_not_change_vgs_gradient(self):
        if not getattr(gsplat_c, 'use_arch35', False):
            self.skipTest('densification signals are arch35-only')
        _, grad_off = self._run(False, False)
        _, grad_both = self._run(True, True)
        self.assertTrue(torch.allclose(grad_off, grad_both, rtol=1e-5, atol=1e-6))


if __name__ == '__main__':
    run_tests()
