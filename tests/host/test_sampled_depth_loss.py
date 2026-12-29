# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ast
import unittest

try:
    import torch
except ImportError:
    torch = None
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "examples" / "fastgs_style" / "runner.py"

# Patchable is_arch35 flag consumed by the extracted function's namespace.
_ARCH35 = [False]


def _load_sampled_depth_loss():
    """AST-extract _sampled_depth_loss without importing runner.py (which pulls
    in torch_npu / imageio and other NPU-only dependencies)."""
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    fn = next(node for node in tree.body
              if isinstance(node, ast.FunctionDef) and node.name == "_sampled_depth_loss")
    namespace = {"torch": torch, "F": torch.nn.functional, "is_arch35": lambda: _ARCH35[0]}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(RUNNER), "exec"), namespace)
    try:
        return namespace["_sampled_depth_loss"]
    except KeyError as exc:
        raise RuntimeError("runner.py does not define _sampled_depth_loss") from exc


def _reference_depth_loss(depths, points, depths_gt, tile_mask, arch35=False):
    """Straight port of the official fix's manual four-corner bilinear sampler
    (upstream #208). Serves as the differential oracle for the fused
    grid_sample implementation under test."""
    batch, height, width, _ = depths.shape
    if points.shape[1] == 0:
        return depths[:, :0].sum()

    x, y = points.unbind(-1)
    x0, y0 = x.floor().long(), y.floor().long()
    dx, dy = x - x0, y - y0
    cols = torch.stack((x0, x0 + 1, x0, x0 + 1), dim=-1)
    rows = torch.stack((y0, y0, y0 + 1, y0 + 1), dim=-1)
    weights = torch.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), dim=-1)
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    indices = rows.clamp(0, height - 1) * width + cols.clamp(0, width - 1)
    active = inside & (weights > 0)
    valid = active.any(dim=-1)
    if tile_mask is not None:
        rendered = tile_mask.reshape(-1).index_select(0, indices.reshape(-1)).reshape_as(active)
        valid = valid & (~active | rendered).all(dim=-1)
        active = active & rendered
    values = depths.reshape(batch, -1).gather(1, indices.flatten(1)).reshape_as(weights)
    sampled = (torch.where(active, values, 0.0) * weights).sum(dim=-1)
    positive = valid & (sampled > 0)
    if not arch35:
        sampled = torch.where(positive, sampled, 1.0).reciprocal()
    disparity = torch.where(positive, sampled, 0.0)
    error = (disparity - depths_gt.reciprocal()).abs()
    return torch.where(valid, error, 0.0).sum() / valid.sum().clamp_min(1)


@unittest.skipIf(torch is None, "CPU PyTorch is required")
class SampledDepthLossTest(unittest.TestCase):
    """Issue #141: only samples whose bilinear footprint was rendered may enter the depth loss."""

    @classmethod
    def setUpClass(cls):
        # staticmethod wrapper: a plain function stored on the class would bind
        # self when accessed through instances and shift every call by one arg.
        cls.loss_fn = staticmethod(_load_sampled_depth_loss())

    def test_empty_points_return_differentiable_zero(self):
        depths, depths_gt = self._make_image()
        depths.requires_grad_(True)
        points = torch.zeros(1, 0, 2)
        loss = self.loss_fn(depths, points, depths_gt, None)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(depths.grad)
        self.assertEqual(depths.grad.abs().sum().item(), 0.0)

    def test_interior_center_samples_exact_pixel(self):
        depths, depths_gt = self._make_image()
        # align_corners=True puts pixel centers at integer coordinates.
        points = torch.tensor([[[2.0, 1.0]]])  # x=2 (col), y=1 (row) -> value 7
        loss = self.loss_fn(depths, points, depths_gt, None)
        self.assertAlmostEqual(loss.item(), abs(1.0 / 7.0 - 0.5), places=6)

    def test_halfway_point_interpolates_four_pixels(self):
        depths, depths_gt = self._make_image()
        points = torch.tensor([[[1.5, 1.5]]])
        loss = self.loss_fn(depths, points, depths_gt, None)
        self.assertAlmostEqual(loss.item(), abs(1.0 / 8.5 - 0.5), places=6)

    def test_half_pixel_beyond_border_keeps_half_weight(self):
        depths, depths_gt = self._make_image()
        # x=3.5 with width=4: half the weight falls on zero padding.
        points = torch.tensor([[[3.5, 1.0]]])
        mask = torch.ones(4, 4, dtype=torch.bool)
        loss = self.loss_fn(depths, points, depths_gt, mask)
        self.assertAlmostEqual(loss.item(), abs(1.0 / 4.0 - 0.5), places=6)

    def test_out_of_image_point_is_invalid(self):
        depths, depths_gt = self._make_image()
        points = torch.tensor([[[8.5, 1.0]]])
        mask = torch.ones(4, 4, dtype=torch.bool)
        loss = self.loss_fn(depths, points, depths_gt, mask)
        self.assertEqual(loss.item(), 0.0)

    def test_mask_none_counts_any_in_image_footprint(self):
        depths, depths_gt = self._make_image()
        points = torch.tensor([[[1.5, 1.5], [8.5, 1.0]]])
        self.assertAlmostEqual(
            self.loss_fn(depths, points, depths_gt, None).item(),
            abs(1.0 / 8.5 - 0.5), places=6)  # only the interior point is valid

    def test_rendered_footprint_is_valid_and_unrendered_is_not(self):
        depths, depths_gt = self._make_image()
        mask = torch.ones(4, 4, dtype=torch.bool)
        mask[:, 3] = False  # col 3 belongs to a skipped tile
        points = torch.tensor([[[1.0, 1.0], [3.0, 1.0]]])
        loss = self.loss_fn(depths, points, depths_gt, mask)
        # only the first point (col 1) survives; second lands in col 3
        self.assertAlmostEqual(loss.item(), abs(1.0 / depths[0, 1, 1].item() - 0.5), places=6)

    def test_footprint_straddling_unrendered_tile_is_invalid(self):
        depths, depths_gt = self._make_image()
        mask = torch.ones(4, 4, dtype=torch.bool)
        mask[:, 3] = False
        # (2.5, 1.0): corners in col 2 (rendered) and col 3 (skipped), each 0.5
        points = torch.tensor([[[2.5, 1.0]]])
        loss = self.loss_fn(depths, points, depths_gt, mask)
        self.assertEqual(loss.item(), 0.0)

    def test_all_invalid_points_yield_zero_loss(self):
        depths, depths_gt = self._make_image()
        points = torch.tensor([[[8.5, 1.0], [-4.0, -4.0]]])
        mask = torch.zeros(4, 4, dtype=torch.bool)
        loss = self.loss_fn(depths, points, depths_gt, mask)
        self.assertEqual(loss.item(), 0.0)

    def test_arch35_branches(self):
        depths, depths_gt = self._make_image()
        points = torch.tensor([[[2.0, 1.0]]])
        _ARCH35[0] = True  # arch35 kernel already reports inverse depth
        try:
            loss_a35 = self.loss_fn(depths, points, depths_gt, None)
        finally:
            _ARCH35[0] = False
        loss_a2 = self.loss_fn(depths, points, depths_gt, None)
        self.assertAlmostEqual(loss_a35.item(), abs(7.0 - 0.5), places=6)
        self.assertAlmostEqual(loss_a2.item(), abs(1.0 / 7.0 - 0.5), places=6)

    def test_skipped_region_depth_gradient_is_zero(self):
        torch.manual_seed(0)
        depths = (torch.rand(1, 6, 6, 1) * 10.0 + 0.5).requires_grad_(True)
        depths_gt = torch.ones(1, 4)
        mask = torch.ones(6, 6, dtype=torch.bool)
        mask[:, 3:] = False  # cols 3-5 skipped this step
        points = torch.tensor([[[1.0, 1.0], [2.0, 1.0],   # rendered region
                                 [4.0, 1.0], [5.0, 1.0]]])  # skipped region
        loss = self.loss_fn(depths, points, depths_gt, mask)
        loss.backward()
        grad = depths.grad
        self.assertGreater(float(grad[:, :, :3, :].abs().sum()), 0.0)
        self.assertTrue(torch.equal(grad[:, :, 3:, :], torch.zeros_like(grad[:, :, 3:, :])),
                        "skipped-region depth pixels must receive exactly zero gradient")

    def test_matches_official_reference_implementation(self):
        torch.manual_seed(7)
        depths = torch.rand(1, 21, 33, 1) * 50.0 + 0.1
        px = torch.empty(1, 4000).uniform_(-3.0, 34.0)
        py = torch.empty(1, 4000).uniform_(-3.0, 22.0)
        points = torch.stack((px, py), dim=-1)
        depths_gt = torch.rand(1, 4000) * 2.0 + 0.3
        mask = torch.rand(21, 33) > 0.3
        for arch35 in (False, True):
            for tile_mask in (None, mask):
                _ARCH35[0] = arch35
                try:
                    mine = self.loss_fn(depths, points, depths_gt, tile_mask)
                finally:
                    _ARCH35[0] = False
                ref = _reference_depth_loss(depths, points, depths_gt, tile_mask, arch35=arch35)
                torch.testing.assert_close(mine, ref, rtol=1e-5, atol=1e-6)

    def _make_image(self, height=4, width=4):
        depths = torch.arange(1, height * width + 1, dtype=torch.float32)
        depths = depths.view(1, height, width, 1)
        depths_gt = torch.full((1, 1), 2.0)
        return depths, depths_gt


if __name__ == "__main__":
    unittest.main()
