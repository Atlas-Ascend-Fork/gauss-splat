# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import math
import gc

import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

from gauss_splat import CameraData, ConfigData, ConfigExtra, GaussianData, Rasterizer, gsplat_c

torch.npu.set_device('npu:0')
torch.manual_seed(42)
np.set_printoptions(threshold=np.inf)

option = {}
option['ACL_OP_DEBUG_LEVEL'] = 1
torch.npu.set_option(option)


def _assert_shape(test_instance, tensor, expected_shape, msg=""):
    actual = tuple(tensor.shape)
    if actual != expected_shape:
        raise AssertionError(f"{msg}: expected {expected_shape}, got {actual}")


def _gen_splats(n_gs, sh_degree, device='npu'):
    # Channel-first layout: means/quats/scales [D,N], sh [K,3,N].
    means = ((torch.rand(n_gs, 3, dtype=torch.float32) - 0.5) * 0.3).t().contiguous()
    quats = torch.randn(n_gs, 4, dtype=torch.float32)
    quats = (quats / quats.norm(dim=-1, keepdim=True)).t().contiguous()
    scales = torch.log(torch.ones(n_gs, 3, dtype=torch.float32) * 0.01).t().contiguous()
    opacities = torch.logit(torch.full((n_gs,), 0.5, dtype=torch.float32))

    k = (sh_degree + 1) ** 2
    sh = torch.zeros(k, 3, n_gs, dtype=torch.float32)
    sh[0].fill_(0.0)
    if k > 1:
        sh[1:] = torch.randn(k - 1, 3, n_gs, dtype=torch.float32) * 0.01

    return {
        "means": means.to(device),
        "quats": quats.to(device),
        "scales": scales.to(device),
        "opacities": opacities.to(device),
        "sh": sh.to(device),
        "is_channel_first": True,
        "alpha_max_enable": True,
        "grad_abs_enable": True,
    }


def _gen_camera(width, height, device='npu'):
    camtoworlds = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0)
    camtoworlds[0, 2, 3] = 4.0

    fx = fy = 50.0
    cx, cy = width / 2.0, height / 2.0
    Ks = torch.tensor([[[fx, 0, cx],
                         [0, fy, cy],
                         [0, 0, 1]]], dtype=torch.float32, device=device)

    render_mode = "RGB"
    return (camtoworlds, Ks, render_mode)


def _golden_rasterization(splats, cam, size, tile_size, active_sh_degree, camera_model):
    width, height = size
    camtoworlds, Ks, render_mode = cam
    viewmats = torch.inverse(camtoworlds)

    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])
    colors_sh = splats["sh"]

    C = viewmats.shape[0]
    num_gs = means.shape[-1]
    B = 1

    rays_o = camtoworlds[0, :3, 3]
    rays_d = means - rays_o.unsqueeze(1)
    rays_d = rays_d / rays_d.norm(dim=0, keepdim=True)
    k = (active_sh_degree + 1) ** 2
    shs = colors_sh.unsqueeze(0).expand(C, -1, -1, -1)
    from gauss_splat import spherical_harmonics
    colors = spherical_harmonics(active_sh_degree, rays_d.reshape(B, 3, num_gs),
                                 shs[0, :k, :, :].reshape(B, k, 3, num_gs))
    colors = (colors + 0.5).clip(min=0.0)

    from gauss_splat import projection_three_dims_gaussian_fused
    vi = torch.ones((B, C, num_gs), device=means.device)
    sigma = torch.ones((1,), device=means.device)
    means2d, depths, conics, opacities_proj, radius, covars2d, colors_proj, cnt, _proj_filter, _vi_culling = \
        projection_three_dims_gaussian_fused(
            means.reshape(B, 3, num_gs), colors, None,
            quats.reshape(B, 4, num_gs), scales.reshape(B, 3, num_gs),
            opacities.reshape(B, num_gs),
            viewmats.reshape(B, C, 4, 4).contiguous(), Ks.reshape(B, C, 3, 3),
            vi, sigma, None, width, height, 0.3, 0.01)

    padded_h = math.ceil(height / tile_size) * tile_size
    padded_w = math.ceil(width / tile_size) * tile_size
    tile_grid = torch.stack(torch.meshgrid(
        torch.arange(0, padded_h, tile_size),
        torch.arange(0, padded_w, tile_size), indexing='ij'), dim=-1).view(-1, 2).to(means.device)

    from gauss_splat import flash_gaussian_build_mask, gaussian_sort, calc_render, get_render_schedule_cpp
    import acl

    ts = tile_size
    pix_coord = torch.stack(torch.meshgrid(
        torch.arange(padded_w), torch.arange(padded_h), indexing='xy'), dim=-1).to(means.device)
    pix_coords = pix_coord.reshape(padded_h // ts, ts, padded_w // ts, ts, 2) \
        .permute(0, 2, 1, 3, 4).reshape(padded_h // ts * padded_w // ts, ts * ts, 2) \
        .permute(0, 2, 1).to(torch.float32).contiguous()

    with torch.no_grad():
        tile_sums_g, tile_offsets_g, tile_depths_g, gauss_index_g = flash_gaussian_build_mask(
            means2d, opacities_proj.unsqueeze(2), conics, covars2d, depths.unsqueeze(2),
            cnt.unsqueeze(2), tile_grid.float(), width, height, tile_size)

        sorted_cnts = tile_offsets_g.squeeze(-1)[:, :, -1]
        sorted_cnts_flatten = sorted_cnts.flatten()
        sorted_offset = torch.cumsum(sorted_cnts_flatten, dim=0)
        tile_sums_3d = tile_sums_g.squeeze(-1)
        tile_sums_cpu = tile_sums_3d.cpu().to(torch.int64)

        vector_num = acl.get_device_capability(0, 1)[0]
        lb_sched_cpu = get_render_schedule_cpp(tile_sums_cpu, vector_num)
        lb_sched_tensor = lb_sched_cpu.npu()
        max_tile_gauss = torch.amax(tile_sums_g).item()

        sorted_gs_ids = gaussian_sort(
            lb_sched_tensor, tile_sums_3d.to(torch.int32), tile_depths_g, gauss_index_g,
            sorted_offset, max_tile_gauss)

    render_colors_list = []
    render_depths_list = []
    for _cam_view in range(C):
        cf_means2 = means2d[0, _cam_view]
        cf_colors3 = colors_proj[0, _cam_view]
        cf_opacity = opacities_proj[0, _cam_view]
        inv_x_0 = conics[0, _cam_view, 0, :]
        inv_x_1 = conics[0, _cam_view, 1, :]
        inv_x_2 = conics[0, _cam_view, 2, :]
        # render metric uses inverse depth (1/z); tile sort below uses direct z
        cf_depth_r = (1.0 / depths[0, _cam_view].clamp(min=1e-6)).unsqueeze(0)
        lb_sched = lb_sched_tensor[0, _cam_view, :]

        view_idx = _cam_view
        start_index = sorted_offset[view_idx - 1] if view_idx > 0 else 0
        end_index = sorted_offset[view_idx]
        sorted_gs_id = sorted_gs_ids[start_index:end_index]

        cf_render_colors, cf_render_depths, _ = calc_render(
            cf_means2, inv_x_0, inv_x_1, inv_x_2, cf_opacity,
            cf_colors3, cf_depth_r, pix_coords, lb_sched, sorted_gs_id)

        nh = padded_h // ts
        nw = padded_w // ts
        rc = cf_render_colors.permute(1, 2, 0).reshape(nh, nw, ts, ts, -1) \
             .transpose(1, 2).reshape(nh * ts, nw * ts, -1).permute(2, 0, 1)[:, :height, :width]
        if cf_render_depths.dim() == 2:
            cf_render_depths = cf_render_depths.unsqueeze(-1)
        rd = cf_render_depths.permute(1, 2, 0).reshape(nh, nw, ts, ts, -1) \
             .transpose(1, 2).reshape(nh * ts, nw * ts, -1).permute(2, 0, 1)[:, :height, :width]

        render_colors_list.append(rc.permute(1, 2, 0))
        render_depths_list.append(rd.permute(1, 2, 0))

    return torch.stack(render_colors_list), torch.stack(render_depths_list)


class TestRasterizerRasterization(TestCase):

    def setUp(self):
        self.test_cases = [
            {"n_gs": 10, "width": 32, "height": 32, "tile_size": 32, "sh_degree": 0},
            {"n_gs": 100, "width": 64, "height": 64, "tile_size": 32, "sh_degree": 1},
            {"n_gs": 500, "width": 128, "height": 128, "tile_size": 32, "sh_degree": 3},
        ]

    def _gen_inputs(self, test_case):
        n_gs = test_case["n_gs"]
        width = test_case["width"]
        height = test_case["height"]
        sh_degree = test_case["sh_degree"]
        tile_size = test_case["tile_size"]

        splats = _gen_splats(n_gs, sh_degree)
        cam = _gen_camera(width, height)
        size = (width, height)

        return splats, cam, size, tile_size, sh_degree

    def _npu_exec(self, splats, cam, size, tile_size, sh_degree):
        rasterizer = Rasterizer()
        render_colors, render_depths, meta = rasterizer.rasterization(
            cam=cam,
            size=size,
            tile_size=tile_size,
            active_sh_degree=sh_degree,
            splats=splats,
            camera_model="pinhole",
        )
        return render_colors.detach().float(), render_depths.detach().float(), meta

    def _golden_exec(self, splats, cam, size, tile_size, sh_degree):
        render_colors, render_depths = _golden_rasterization(
            splats, cam, size, tile_size, sh_degree, "pinhole")
        return render_colors.detach().float(), render_depths.detach().float()

    def test_rasterization_output_shape(self):
        for tc in self.test_cases:
            with self.subTest(**tc):
                splats, cam, size, tile_size, sh_degree = self._gen_inputs(tc)
                npu_colors, npu_depths, meta = self._npu_exec(splats, cam, size, tile_size, sh_degree)
                C = 1
                _assert_shape(self, npu_colors, (C, tc["height"], tc["width"], 3), "colors")
                _assert_shape(self, npu_depths, (C, tc["height"], tc["width"], 1), "depths")
                del splats, cam, npu_colors, npu_depths, meta
                gc.collect()
                torch.npu.empty_cache()

    def test_rasterization_colors_match(self):
        for tc in self.test_cases:
            with self.subTest(**tc):
                splats, cam, size, tile_size, sh_degree = self._gen_inputs(tc)
                golden_colors, golden_depths = self._golden_exec(splats, cam, size, tile_size, sh_degree)
                npu_colors, npu_depths, _ = self._npu_exec(splats, cam, size, tile_size, sh_degree)
                diff = (golden_colors.cpu() - npu_colors.cpu()).abs()
                self.assertLess(diff.max().item(), 0.02,
                    f"max color diff {diff.max().item():.6f}")
                del splats, cam, golden_colors, golden_depths, npu_colors, npu_depths
                gc.collect()
                torch.npu.empty_cache()

    def test_rasterization_depths_match(self):
        for tc in self.test_cases:
            with self.subTest(**tc):
                splats, cam, size, tile_size, sh_degree = self._gen_inputs(tc)
                golden_colors, golden_depths = self._golden_exec(splats, cam, size, tile_size, sh_degree)
                npu_colors, npu_depths, _ = self._npu_exec(splats, cam, size, tile_size, sh_degree)
                self.assertRtolEqual(
                    golden_depths.cpu().numpy(),
                    npu_depths.cpu().numpy(),
                )
                del splats, cam, golden_colors, golden_depths, npu_colors, npu_depths
                gc.collect()
                torch.npu.empty_cache()

    def test_rasterization_meta(self):
        for tc in self.test_cases:
            with self.subTest(**tc):
                splats, cam, size, tile_size, sh_degree = self._gen_inputs(tc)
                _, _, meta = self._npu_exec(splats, cam, size, tile_size, sh_degree)
                self.assertEqual(meta["width"], tc["width"])
                self.assertEqual(meta["height"], tc["height"])
                self.assertEqual(meta["n_cameras"], 1)
                self.assertIn("means2d", meta)
                self.assertIn("radii", meta)
                self.assertIn("alpha_max", meta)
                self.assertIn("grad_abs", meta)
                if getattr(gsplat_c, "use_arch35", False):
                    self.assertIsNotNone(meta["gaussian_ids"])
                    ids = meta["gaussian_ids"]
                    self.assertLessEqual(ids.numel(), tc["n_gs"])
                    if ids.numel():
                        self.assertGreaterEqual(ids.min().item(), 0)
                        self.assertLess(ids.max().item(), tc["n_gs"])
                        self.assertEqual(torch.unique(ids).numel(), ids.numel())
                    self.assertIsNotNone(meta["alpha_max"])
                    self.assertIsNotNone(meta["grad_abs"])
                    self.assertEqual(tuple(meta["alpha_max"].shape), (1, 1, tc["n_gs"]))
                    self.assertEqual(tuple(meta["grad_abs"].shape), (1, 1, 2, tc["n_gs"]))
                else:
                    self.assertIsNone(meta["alpha_max"])
                    self.assertIsNone(meta["grad_abs"])
                del splats, cam, meta
                gc.collect()
                torch.npu.empty_cache()

    def test_rasterization_signals_disabled_by_default(self):
        tc = self.test_cases[0]
        splats, cam, size, tile_size, sh_degree = self._gen_inputs(tc)
        splats.pop("alpha_max_enable", None)
        splats.pop("grad_abs_enable", None)
        _, _, meta = self._npu_exec(splats, cam, size, tile_size, sh_degree)
        self.assertIsNone(meta["alpha_max"])
        self.assertIsNone(meta["grad_abs"])
        del splats, cam, meta
        gc.collect()
        torch.npu.empty_cache()


class TestRasterizerStateCaching(TestCase):

    def setUp(self):
        torch.manual_seed(99)

    def test_state_cached_across_calls(self):
        rasterizer = Rasterizer()
        n_gs = 20
        sh_degree = 0
        width, height, tile_size = 32, 32, 32

        splats = _gen_splats(n_gs, sh_degree)
        cam = _gen_camera(width, height)

        rasterizer.rasterization(
            cam=cam, size=(width, height), tile_size=tile_size,
            active_sh_degree=sh_degree, splats=splats, camera_model="pinhole",
        )
        self.assertIsNotNone(rasterizer.tile_grid)
        self.assertIsNotNone(rasterizer.pix_coord)
        self.assertEqual(rasterizer.padded_width, 32)
        self.assertEqual(rasterizer.padded_height, 32)
        self.assertEqual(rasterizer._geometry_key, (width, height, tile_size, splats["means"].device))

        cached_tile_grid = rasterizer.tile_grid
        cached_pix_coord = rasterizer.pix_coord

        splats2 = _gen_splats(n_gs, sh_degree)
        rasterizer.rasterization(
            cam=cam, size=(width, height), tile_size=tile_size,
            active_sh_degree=sh_degree, splats=splats2, camera_model="pinhole",
        )
        self.assertIs(rasterizer.tile_grid, cached_tile_grid)
        self.assertIs(rasterizer.pix_coord, cached_pix_coord)

    def test_fresh_rasterizer_no_cache(self):
        rasterizer = Rasterizer()
        self.assertIsNone(rasterizer.tile_grid)
        self.assertIsNone(rasterizer.pix_coord)
        self.assertIsNone(rasterizer.padded_width)
        self.assertIsNone(rasterizer.padded_height)
        self.assertIsNone(rasterizer._geometry_key)


class TestRasterizerNonAlignedSize(TestCase):

    def test_non_aligned_output_shape(self):
        test_cases = [
            {"n_gs": 30, "width": 48, "height": 48, "tile_size": 32, "sh_degree": 0},
            {"n_gs": 50, "width": 100, "height": 66, "tile_size": 32, "sh_degree": 1},
        ]
        for tc in test_cases:
            with self.subTest(**tc):
                splats = _gen_splats(tc["n_gs"], tc["sh_degree"])
                cam = _gen_camera(tc["width"], tc["height"])
                rasterizer = Rasterizer()
                render_colors, render_depths, _ = rasterizer.rasterization(
                    cam=cam, size=(tc["width"], tc["height"]),
                    tile_size=tc["tile_size"], active_sh_degree=tc["sh_degree"],
                    splats=splats, camera_model="pinhole",
                )
                _assert_shape(self, render_colors, (1, tc["height"], tc["width"], 3), "colors")
                _assert_shape(self, render_depths, (1, tc["height"], tc["width"], 1), "depths")
                del splats, cam, render_colors, render_depths
                gc.collect()
                torch.npu.empty_cache()

    def test_non_aligned_padded_dims(self):
        rasterizer = Rasterizer()
        splats = _gen_splats(10, 0)
        cam = _gen_camera(48, 48)
        rasterizer.rasterization(
            cam=cam, size=(48, 48), tile_size=32,
            active_sh_degree=0, splats=splats, camera_model="pinhole",
        )
        self.assertEqual(rasterizer.padded_width, 64)
        self.assertEqual(rasterizer.padded_height, 64)


class TestRasterizerValidation(TestCase):

    def test_invalid_means_shape(self):
        rasterizer = Rasterizer()
        splats = {
            "means": torch.randn(10, 2, device='npu'),
            "quats": torch.randn(4, 10, device='npu'),
            "scales": torch.zeros(3, 10, device='npu'),
            "opacities": torch.zeros(10, device='npu'),
            "sh": torch.zeros(1, 3, 10, device='npu'),
            "is_channel_first": True,
        }
        cam = _gen_camera(32, 32)
        with self.assertRaises(ValueError):
            rasterizer.rasterization(
                cam=cam, size=(32, 32), tile_size=32,
                active_sh_degree=0, splats=splats, camera_model="pinhole",
            )

    def test_invalid_quats_shape(self):
        rasterizer = Rasterizer()
        splats = {
            "means": torch.randn(3, 10, device='npu'),
            "quats": torch.randn(3, 10, device='npu'),
            "scales": torch.zeros(3, 10, device='npu'),
            "opacities": torch.zeros(10, device='npu'),
            "sh": torch.zeros(1, 3, 10, device='npu'),
            "is_channel_first": True,
        }
        cam = _gen_camera(32, 32)
        with self.assertRaises(ValueError):
            rasterizer.rasterization(
                cam=cam, size=(32, 32), tile_size=32,
                active_sh_degree=0, splats=splats, camera_model="pinhole",
            )

    def test_invalid_render_mode(self):
        rasterizer = Rasterizer()
        splats = _gen_splats(10, 0)
        camtoworlds = torch.eye(4, device='npu').unsqueeze(0)
        camtoworlds[0, 2, 3] = 4.0
        Ks = torch.tensor([[[300.0, 0, 16.0], [0, 300.0, 16.0], [0, 0, 1]]], device='npu')
        cam = (camtoworlds, Ks, "INVALID")
        with self.assertRaises(ValueError):
            rasterizer.rasterization(
                cam=cam, size=(32, 32), tile_size=32,
                active_sh_degree=0, splats=splats, camera_model="pinhole",
            )

def _gen_multi_camera(width, height, n_cams=2, device='npu'):
    camtoworlds = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).expand(n_cams, -1, -1).clone()
    for i in range(n_cams):
        camtoworlds[i, 2, 3] = 4.0 + i * 0.5

    fx = fy = 50.0
    cx, cy = width / 2.0, height / 2.0
    Ks = torch.tensor([[[fx, 0, cx],
                         [0, fy, cy],
                         [0, 0, 1]]], dtype=torch.float32, device=device).expand(n_cams, -1, -1).clone()

    render_mode = "RGB"
    return (camtoworlds, Ks, render_mode)


class TestRasterizerMultiCamera(TestCase):

    def setUp(self):
        torch.manual_seed(123)

    def test_tile_sampling_rotates_once_per_multi_camera_render(self):
        splats = _gen_splats(128, 0)
        splats["means"][2] += 3.0
        gs = GaussianData(splats["means"], splats["quats"], splats["scales"],
                          splats["opacities"], splats["sh"][:1], splats["sh"][1:])
        _, ks, _ = _gen_multi_camera(64, 64)
        camera = CameraData(64, 64, torch.eye(4, device="npu").repeat(2, 1, 1), ks)
        config = ConfigData(sh_degree=0, channel_first=True)
        extra = ConfigExtra(tile_sample_ratio=0.5)
        renderer = Rasterizer()
        covered = torch.zeros(64, 64, dtype=torch.bool)
        for _ in range(2):
            _, _, _, info = renderer.rasterize(gs, camera, config, config_extra=extra)
            mask = info["tile_sample_mask"].cpu()
            self.assertEqual(info["tile_sample_ratio_eff"], 0.5)
            self.assertEqual(mask.sum().item(), 2048)
            self.assertEqual(len(info["view_infos"]), 2)
            for view in info["view_infos"]:
                self.assertTrue(torch.equal(mask, view["tile_sample_mask"].cpu()))
            covered |= mask
        self.assertTrue(covered.all().item())

    def test_multi_camera_output_shape(self):
        n_cams = 2
        n_gs = 20
        width, height, tile_size, sh_degree = 32, 32, 32, 0

        splats = _gen_splats(n_gs, sh_degree)
        cam = _gen_multi_camera(width, height, n_cams)
        rasterizer = Rasterizer()
        render_colors, render_depths, meta = rasterizer.rasterization(
            cam=cam, size=(width, height), tile_size=tile_size,
            active_sh_degree=sh_degree, splats=splats, camera_model="pinhole",
        )
        _assert_shape(self, render_colors, (n_cams, height, width, 3), "colors")
        _assert_shape(self, render_depths, (n_cams, height, width, 1), "depths")
        self.assertEqual(meta["n_cameras"], n_cams)
        del splats, cam, render_colors, render_depths, meta
        gc.collect()
        torch.npu.empty_cache()

    def test_multi_camera_different_positions(self):
        n_cams = 2
        n_gs = 50
        width, height, tile_size, sh_degree = 64, 64, 32, 0

        splats = _gen_splats(n_gs, sh_degree)

        camtoworlds = torch.eye(4, dtype=torch.float32, device='npu').unsqueeze(0).expand(n_cams, -1, -1).clone()
        camtoworlds[0, 2, 3] = 4.0
        camtoworlds[1, 0, 3] = 2.0
        camtoworlds[1, 2, 3] = 4.0

        fx = fy = 50.0
        cx, cy = width / 2.0, height / 2.0
        Ks = torch.tensor([[[fx, 0, cx],
                             [0, fy, cy],
                             [0, 0, 1]]], dtype=torch.float32, device='npu').expand(n_cams, -1, -1).clone()
        cam = (camtoworlds, Ks, "RGB")

        rasterizer = Rasterizer()
        render_colors, render_depths, meta = rasterizer.rasterization(
            cam=cam, size=(width, height), tile_size=tile_size,
            active_sh_degree=sh_degree, splats=splats, camera_model="pinhole",
        )
        _assert_shape(self, render_colors, (n_cams, height, width, 3), "colors")
        _assert_shape(self, render_depths, (n_cams, height, width, 1), "depths")
        self.assertEqual(meta["n_cameras"], n_cams)
        del splats, cam, render_colors, render_depths, meta
        gc.collect()
        torch.npu.empty_cache()

class TestRasterizerMinimalGaussians(TestCase):

    def setUp(self):
        torch.manual_seed(7)

    def test_visible_gaussian_ids(self):
        if not getattr(gsplat_c, "use_arch35", False):
            self.skipTest("A5 dense_indices output is required")
        splats = _gen_splats(3, 0)
        splats["means"] = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, -3.0],
                                         [0.1, 0.0, 3.0]], device='npu').t().contiguous()
        camtoworlds = torch.eye(4, device='npu').unsqueeze(0)
        ks = torch.tensor([[[50.0, 0.0, 16.0], [0.0, 50.0, 16.0],
                            [0.0, 0.0, 1.0]]], device='npu')
        _, _, meta = Rasterizer().rasterization(
            cam=(camtoworlds, ks, "RGB"), size=(32, 32), tile_size=32,
            active_sh_degree=0, splats=splats)
        self.assertEqual(meta["gaussian_ids"].tolist(), [0, 2])

    def test_single_gaussian(self):
        rasterizer = Rasterizer()
        splats = _gen_splats(1, 0)
        cam = _gen_camera(32, 32)
        render_colors, render_depths, meta = rasterizer.rasterization(
            cam=cam, size=(32, 32), tile_size=32,
            active_sh_degree=0, splats=splats, camera_model="pinhole",
        )
        _assert_shape(self, render_colors, (1, 32, 32, 3))
        _assert_shape(self, render_depths, (1, 32, 32, 1))
        self.assertEqual(meta["n_cameras"], 1)

    def test_gaussian_behind_camera(self):
        rasterizer = Rasterizer()
        means = torch.tensor([[0.0], [0.0], [-100.0]], device='npu')
        quats = torch.tensor([[1.0], [0.0], [0.0], [0.0]], device='npu')
        scales = torch.log(torch.ones(3, 1, device='npu') * 0.001)
        opacities = torch.logit(torch.tensor([0.01], device='npu'))
        splats = {
            "means": means,
            "quats": quats,
            "scales": scales,
            "opacities": opacities,
            "sh": torch.zeros(1, 3, 1, device='npu'),
            "is_channel_first": True,
        }
        cam = _gen_camera(32, 32)
        render_colors, render_depths, meta = rasterizer.rasterization(
            cam=cam, size=(32, 32), tile_size=32,
            active_sh_degree=0, splats=splats, camera_model="pinhole",
        )
        self.assertEqual(render_colors.shape[0], 1)
        self.assertEqual(render_depths.shape[0], 1)


class TestRasterizerSignalRemap(TestCase):
    """Single/both signal switches must expose the same original-dense-index layout."""

    N_GS = 64
    N_CULL = 16

    def _gen_culling_inputs(self, width=64, height=64, tile_size=32, sh_degree=0):
        torch.manual_seed(2026)
        splats = _gen_splats(self.N_GS, sh_degree)
        # Push the first N_CULL gaussians far outside the view frustum so
        # gaussian_filter culls them and dense_indices becomes non-identity.
        splats["means"][:, :self.N_CULL] = torch.tensor(
            [[1.0e4], [1.0e4], [0.0]], dtype=torch.float32, device='npu')
        cam = _gen_camera(width, height)
        return splats, cam, (width, height), tile_size, sh_degree

    def _run_case(self, is_alpha, is_grad):
        splats, cam, size, tile_size, sh_degree = self._gen_culling_inputs()
        splats["means"] = splats["means"].detach().requires_grad_(True)
        splats["alpha_max_enable"] = is_alpha
        splats["grad_abs_enable"] = is_grad
        rasterizer = Rasterizer()
        colors, _, meta = rasterizer.rasterization(
            cam=cam, size=size, tile_size=tile_size,
            active_sh_degree=sh_degree, splats=splats, camera_model="pinhole")
        colors.sum().backward()
        return meta

    def _culled_mask(self, meta):
        ids = meta["gaussian_ids"]
        self.assertIsNotNone(ids)
        self.assertLess(ids.numel(), self.N_GS)
        mask = torch.ones(self.N_GS, dtype=torch.bool, device=ids.device)
        mask[ids.long()] = False
        return mask

    def test_alpha_max_single_signal_remap_matches_both_on_culling(self):
        if not getattr(gsplat_c, "use_arch35", False):
            self.skipTest("densification signals are arch35-only")
        meta_alpha = self._run_case(True, False)
        self.assertIsNotNone(meta_alpha["alpha_max"])
        self.assertIsNone(meta_alpha["grad_abs"])
        mask = self._culled_mask(meta_alpha)
        alpha = meta_alpha["alpha_max"].detach().reshape(-1)
        self.assertEqual(float(alpha[mask].abs().max()), 0.0)

        meta_both = self._run_case(True, True)
        self.assertTrue(torch.allclose(
            alpha, meta_both["alpha_max"].detach().reshape(-1),
            rtol=1e-5, atol=1e-6))

    def test_grad_abs_single_signal_remap_matches_both_on_culling(self):
        if not getattr(gsplat_c, "use_arch35", False):
            self.skipTest("densification signals are arch35-only")
        meta_grad = self._run_case(False, True)
        self.assertIsNone(meta_grad["alpha_max"])
        self.assertIsNotNone(meta_grad["grad_abs"])
        mask = self._culled_mask(meta_grad)
        grad = meta_grad["grad_abs"].detach().reshape(2, -1)
        self.assertEqual(float(grad[:, mask].abs().max()), 0.0)

        meta_both = self._run_case(True, True)
        self.assertTrue(torch.allclose(
            grad, meta_both["grad_abs"].detach().reshape(2, -1),
            rtol=1e-5, atol=1e-6))


class TestRasterizerPoseRefine(TestCase):
    """Config-driven camera pose gradient gating (camera_grad_enable) on arch35.

    camera_grad_enable uniformly gates all camera pose gradients: both the
    projection-backward v_viewmats/v_ks outputs and the sh_preprocess camtoworlds
    translation gradient. When off, neither path returns camera gradients even if
    the inputs require grad.
    """

    N = 64

    def setUp(self):
        if not getattr(gsplat_c, "use_arch35", False):
            self.skipTest("pose refine camera grads are arch35-only")

    def _gen_visible(self, pose):
        torch.manual_seed(7)
        means = torch.randn(3, self.N, device="npu") * 0.2
        means[2] += 3.0                       # in front of an identity camera looking +z
        quats = torch.tensor([[1.0], [0.0], [0.0], [0.0]], device="npu").repeat(1, self.N)
        scales = torch.log(torch.full((3, self.N), 0.1, device="npu"))
        opacities = torch.logit(torch.full((self.N,), 0.8, device="npu"))
        sh = torch.zeros(4, 3, self.N, device="npu")
        sh[1] = 0.5                           # degree-1 SH so rays_d contributes grad
        return {
            "means": means.contiguous().detach().requires_grad_(True),
            "quats": quats.contiguous(),
            "scales": scales,
            "opacities": opacities,
            "sh": sh,
            "is_channel_first": True,
            "alpha_max_enable": False,
            "grad_abs_enable": False,
            "camera_grad_enable": pose,
        }

    def _run(self, pose, require_camera_grad):
        splats = self._gen_visible(pose)
        camtoworlds, ks, mode = self._gen_camera()
        camtoworlds = camtoworlds.detach().requires_grad_(require_camera_grad)
        ks = ks.detach().requires_grad_(require_camera_grad)
        rasterizer = Rasterizer()
        colors, _, meta = rasterizer.rasterization(
            cam=(camtoworlds, ks, mode), size=(64, 64), tile_size=32,
            active_sh_degree=1, splats=splats)
        self.assertGreater(meta["gaussian_ids"].numel(), 0)
        vm = rasterizer.rast_ctx.proj_backward_outputs["v_viewmats"]
        ksb = rasterizer.rast_ctx.proj_backward_outputs["v_ks"]
        colors.sum().backward()
        return camtoworlds, ks, vm, ksb

    @staticmethod
    def _gen_camera():
        camtoworlds = torch.eye(4, device="npu").unsqueeze(0)
        ks = torch.tensor([[[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]]], device="npu")
        return camtoworlds, ks, "RGB"

    def test_config_camera_grad_enable_allocates_and_computes_camera_grad(self):
        cam, ks, vm, ksb = self._run(pose=True, require_camera_grad=True)
        self.assertIsNotNone(vm)
        self.assertIsNotNone(ksb)
        self.assertEqual(tuple(vm.shape), (1, 1, 16))
        self.assertEqual(tuple(ksb.shape), (1, 1, 9))
        self.assertGreater(float(vm.abs().sum()), 0.0)
        self.assertGreater(float(ksb.abs().sum()), 0.0)
        self.assertIsNotNone(cam.grad)
        self.assertIsNotNone(ks.grad)
        self.assertGreater(float(cam.grad[0, :3, 3].abs().sum()), 0.0)

    def test_camera_grad_enable_off_skips_camera_buffers(self):
        cam, ks, vm, ksb = self._run(pose=False, require_camera_grad=False)
        self.assertIsNone(vm)
        self.assertIsNone(ksb)
        self.assertIsNone(cam.grad)
        self.assertIsNone(ks.grad)

    def test_camera_grad_enable_off_gates_all_camera_grads(self):
        # camera_grad_enable uniformly gates all camera pose gradients: without it
        # v_viewmats/v_ks are NOT allocated, ks (only consumed by the projection)
        # gets no gradient, and the sh_preprocess direction path does not return the
        # camtoworlds translation gradient either, even if requires_grad is set.
        cam, ks, vm, ksb = self._run(pose=False, require_camera_grad=True)
        self.assertIsNone(vm)
        self.assertIsNone(ksb)
        self.assertIsNone(ks.grad)
        self.assertIsNone(cam.grad)

    def _gen_numeric_splats(self, pose):
        # Single large Gaussian covering the whole 32x32 image: every pixel is well
        # above the render alpha threshold, so finite differences stay smooth.
        torch.manual_seed(7)
        means = torch.tensor([[0.2], [-0.1], [3.0]], device="npu")
        quats = torch.tensor([[1.0], [0.0], [0.0], [0.0]], device="npu")
        scales = torch.log(torch.full((3, 1), 1.5, device="npu"))
        opacities = torch.logit(torch.full((1,), 0.5, device="npu"))
        sh = torch.zeros(4, 3, 1, device="npu")
        sh[1] = 0.05
        return {
            "means": means.contiguous().detach().requires_grad_(True),
            "quats": quats.contiguous(),
            "scales": scales,
            "opacities": opacities,
            "sh": sh,
            "is_channel_first": True,
            "alpha_max_enable": False,
            "grad_abs_enable": False,
            "camera_grad_enable": pose,
        }

    @staticmethod
    def _gen_numeric_camera():
        camtoworlds = torch.eye(4, dtype=torch.float32, device="npu").unsqueeze(0)
        ks = torch.tensor([[[20.0, 0.0, 16.0],
                            [0.0, 20.0, 16.0],
                            [0.0, 0.0, 1.0]]], dtype=torch.float32, device="npu")
        return camtoworlds, ks

    def _numeric_loss(self, cam, ks, weights, pose):
        splats = self._gen_numeric_splats(pose)
        rasterizer = Rasterizer()
        colors, _, _ = rasterizer.rasterization(
            cam=(cam, ks, "RGB"), size=(32, 32), tile_size=32,
            active_sh_degree=1, splats=splats)
        return (colors * weights).sum()

    @torch.no_grad()
    def _numeric_loss_from_numpy(self, cam_np, ks_np, weights, pose):
        cam = torch.tensor(cam_np, dtype=torch.float32, device="npu").unsqueeze(0)
        ks = torch.tensor(ks_np, dtype=torch.float32, device="npu").unsqueeze(0)
        return float(self._numeric_loss(cam, ks, weights, pose).item())

    def test_camera_grad_matches_finite_difference(self):
        # Default differentiable path: cam.grad (projection + SH paths) and ks.grad
        # must match central finite differences, not just be non-None/non-zero.
        weights = torch.linspace(0.5, 1.5, 32 * 32 * 3, device="npu").reshape(32, 32, 3)
        cam, ks = self._gen_numeric_camera()
        cam.requires_grad_(True)
        ks.requires_grad_(True)
        loss = self._numeric_loss(cam, ks, weights, pose=True)
        loss.backward()
        self.assertIsNotNone(cam.grad)
        self.assertIsNotNone(ks.grad)

        cam_np = cam.detach().cpu().numpy()[0]
        ks_np = ks.detach().cpu().numpy()[0]
        eps = 5e-3
        cam_fd = np.zeros((4, 4), dtype=np.float32)
        for i in range(4):
            for j in range(4):
                plus = cam_np.copy()
                minus = cam_np.copy()
                plus[i, j] += eps
                minus[i, j] -= eps
                lp = self._numeric_loss_from_numpy(plus, ks_np, weights, pose=True)
                lm = self._numeric_loss_from_numpy(minus, ks_np, weights, pose=True)
                cam_fd[i, j] = (lp - lm) / (2 * eps)
        torch.testing.assert_close(
            cam.grad.cpu()[0], torch.from_numpy(cam_fd),
            atol=2e-2, rtol=1e-2, msg=lambda m: f"camtoworlds grad: {m}")

        # Only fx/fy/cx/cy are published by the A5 projection backward kernel.
        keep = ((0, 0), (0, 2), (1, 1), (1, 2))
        ks_fd = np.zeros((3, 3), dtype=np.float32)
        for i, j in keep:
            plus = ks_np.copy()
            minus = ks_np.copy()
            plus[i, j] += eps
            minus[i, j] -= eps
            lp = self._numeric_loss_from_numpy(cam_np, plus, weights, pose=True)
            lm = self._numeric_loss_from_numpy(cam_np, minus, weights, pose=True)
            ks_fd[i, j] = (lp - lm) / (2 * eps)
        ks_grad = ks.grad.cpu().numpy()[0]
        mask = np.zeros((3, 3), dtype=bool)
        for i, j in keep:
            mask[i, j] = True
        self.assertTrue(np.all(ks_grad[~mask] == 0.0))
        np.testing.assert_allclose(ks_grad[mask], ks_fd[mask], rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    run_tests()
