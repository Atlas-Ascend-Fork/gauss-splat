# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Operator-level checks for aclnnDensifySplit (arch35 / A5 only).

Compares the fused clone/split kernel with a torch reference that uses the same
explicit standard-normal noise, covering stable output ordering and both the
ordinary (long_axis=0) and long-axis (long_axis=1, edc=0/1) geometry.
"""

import unittest
from itertools import product

import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401

    _NPU_READY = torch.npu.is_available()
except Exception:  # pragma: no cover - CPU-only environments
    _NPU_READY = False

if _NPU_READY:
    import gauss_splat.gsplat_c as _C  # noqa: E402


def _rotmats(quats):
    """quats [4,S] channel-first -> R [3,3,S] with the kernel's row-major order."""
    w, x, y, z = F.normalize(quats, dim=0, eps=1e-12)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        dim=0,
    ).reshape(3, 3, -1)


def _reference(means, quats, raw_scales, raw_opacity, scales, sh, clone_mask, split_mask,
               noise, long_axis, edc):
    clone_idx = torch.where(clone_mask)[0]
    split_idx = torch.where(split_mask)[0]
    c, s = clone_idx.numel(), split_idx.numel()
    m = c + 2 * s

    om = torch.empty(3, m, device=means.device, dtype=means.dtype)
    os_ = torch.empty(3, m, device=means.device, dtype=means.dtype)
    oo = torch.empty(m, 1, device=means.device, dtype=means.dtype)
    oq = torch.empty(4, m, device=means.device, dtype=means.dtype)
    osh = torch.empty(sh.shape[0], 3, m, device=sh.device, dtype=sh.dtype)

    om[:, :c] = means[:, clone_idx]
    os_[:, :c] = raw_scales[:, clone_idx]
    oo[:c] = raw_opacity[clone_idx]
    oq[:, :c] = quats[:, clone_idx]
    osh[:, :, :c] = sh[:, :, clone_idx]

    if s > 0:
        r = _rotmats(quats[:, split_idx])
        parent_mean = means[:, split_idx]
        if long_axis == 0:
            n0 = noise[:, 0:s] * scales[:, split_idx]
            n1 = noise[:, s:2 * s] * scales[:, split_idx]
            d0 = torch.einsum("ijc,jc->ic", r, n0)
            d1 = torch.einsum("ijc,jc->ic", r, n1)
            child_mean = (parent_mean + d0, parent_mean + d1)
            child_std = scales[:, split_idx] * 0.625
            child_opa = raw_opacity[split_idx]
        else:
            std = scales[:, split_idx]
            value, index = std.max(dim=0)
            axis = torch.zeros_like(std, dtype=torch.bool).scatter_(0, index.unsqueeze(0), True)
            offset = std * axis * (1.5 if edc else 0.5)
            delta = torch.einsum("ijc,jc->ic", r, offset)
            child_mean = (parent_mean + delta, parent_mean - delta)
            if edc:
                child_std = std * 0.85
                child_std = torch.where(axis, (value * 0.5).unsqueeze(0), child_std)
            else:
                child_std = std * 0.75
            child_opa = raw_opacity[split_idx] * 0.6
        om[:, c:c + s] = child_mean[0]
        om[:, c + s:] = child_mean[1]
        os_[:, c:c + s] = torch.log(child_std)
        os_[:, c + s:] = torch.log(child_std)
        oo[c:c + s] = child_opa
        oo[c + s:] = child_opa
        oq[:, c:c + s] = quats[:, split_idx]
        oq[:, c + s:] = quats[:, split_idx]
        osh[:, :, c:c + s] = sh[:, :, split_idx]
        osh[:, :, c + s:] = sh[:, :, split_idx]

    return {"om": om, "oq": oq, "os": os_, "oo": oo, "osh": osh}


def _make_case(n, ksh, sel, long_axis, edc, device):
    g = torch.Generator(device="cpu").manual_seed(23 + n)
    means = torch.randn(3, n, generator=g).to(device)
    quats = torch.randn(4, n, generator=g).to(device)
    raw_scales = torch.randn(3, n, generator=g).to(device)
    raw_opacity = torch.randn(n, 1, generator=g).to(device)
    sh = torch.randn(ksh, 3, n, generator=g).to(device)

    clone_mask = torch.zeros(n, dtype=torch.uint8, device=device)
    split_mask = torch.zeros(n, dtype=torch.uint8, device=device)
    for i in range(n):
        if sel == "all_split":
            split_mask[i] = 1
        elif sel == "mixed":
            if i % 3 == 0:
                clone_mask[i] = 1
            elif i % 3 == 1:
                split_mask[i] = 1
        elif sel == "clone_only":
            clone_mask[i] = 1
        elif sel == "split_only":
            split_mask[i] = 1
        # "none": both stay zero

    clones = int(clone_mask.sum().item())
    splits = int(split_mask.sum().item())
    m = clones + 2 * splits
    noise = (torch.randn(3, 2 * splits, generator=g).to(device)
             if (splits and long_axis == 0) else torch.empty(3, 0, device=device))
    return means, quats, raw_scales, raw_opacity, torch.exp(raw_scales), sh, \
        clone_mask, split_mask, noise, clones, splits, m


@unittest.skipUnless(_NPU_READY, "A5 NPU device is required for densify_split kernel tests")
class TestDensifySplit(unittest.TestCase):
    @staticmethod
    def _operator_cases():
        sizes = (1, 63, 64, 65, 895, 896, 897, 1793, 114689)
        masks = ("all_split", "mixed", "clone_only", "none")
        for n in sizes:
            ksh_values = (0, 4) if n in (1, 897) else (4,)
            geometry = ((0, 0), (1, 0), (1, 1)) if n in (1, 896, 897) else ((0, 0),)
            for sel, ksh, (long_axis, edc) in product(masks, ksh_values, geometry):
                yield n, ksh, sel, long_axis, edc

    @classmethod
    def setUpClass(cls):
        if _NPU_READY:
            torch.npu.set_device("npu:0")

    def test_large_n_split_base_alignment(self):
        """N>=2M regression: split base must not be read from a stale count line."""
        n, ksh, stride = 2_100_000, 1, 500
        device = "npu:0"
        g = torch.Generator().manual_seed(7)
        means = torch.randn(3, n, generator=g).to(device)
        quats = torch.randn(4, n, generator=g).to(device)
        raw_scales = torch.randn(3, n, generator=g).to(device)
        raw_opacity = torch.randn(n, 1, generator=g).to(device)
        sh = torch.randn(ksh, 3, n, generator=g).to(device)
        scales = torch.exp(raw_scales)
        clone_mask = torch.zeros(n, dtype=torch.uint8, device=device)
        split_mask = torch.zeros(n, dtype=torch.uint8, device=device)
        split_mask[::stride] = 1
        splits = int(split_mask.sum().item())
        m = 2 * splits
        noise = torch.randn(3, m, generator=g).to(device)

        expected = _reference(means, quats, raw_scales, raw_opacity, scales, sh,
                              clone_mask.bool(), split_mask.bool(), noise, 0, 0)
        # The original bug was not deterministic (about 8/10 failures at N=2.1M).
        # Repeat the launch so a clean single run cannot produce a false pass.
        repeats = 10
        for iteration in range(repeats):
            out = _C.densify_split(
                means, quats, raw_scales, raw_opacity, scales, raw_opacity,
                sh[:0], sh, sh[:0, :1, :], sh[:0, :1, :],
                clone_mask, split_mask, noise,
                0, splits, 0, 0,
            )
            torch.npu.synchronize()
            om, oq, os_, oo, _odc, osh, _odo, _oro = out
            for name, actual in (("om", om), ("oq", oq), ("os", os_), ("oo", oo), ("osh", osh)):
                self.assertEqual(tuple(actual.shape), tuple(expected[name].shape), name)
                torch.testing.assert_close(actual, expected[name], rtol=1e-4, atol=1e-4,
                                           msg=f"large-N {name} mismatch n={n} iteration={iteration}")

    def test_operator(self):
        for n, ksh, sel, long_axis, edc in self._operator_cases():
            with self.subTest(n=n, ksh=ksh, sel=sel, long_axis=long_axis, edc=edc):
                self._run_one(n, ksh, sel, long_axis, edc)

    def _run_one(self, n, ksh, sel, long_axis, edc):
        device = "npu:0"
        means, quats, raw_scales, raw_opacity, scales, sh, clone_mask, split_mask, \
            noise, clones, splits, m = _make_case(n, ksh, sel, long_axis, edc, device)
        if m == 0:
            return

        out = _C.densify_split(
            means, quats, raw_scales, raw_opacity, scales, raw_opacity,
            sh[:0], sh, sh[:0, :1, :], sh[:0, :1, :],
            clone_mask, split_mask, noise,
            clones, splits, long_axis, edc,
        )
        om, oq, os_, oo, _odc, osh, _odo, _oro = out
        expected = _reference(means, quats, raw_scales, raw_opacity, scales, sh,
                              clone_mask.bool(), split_mask.bool(), noise, long_axis, edc)

        for name, actual in (("om", om), ("oq", oq), ("os", os_), ("oo", oo), ("osh", osh)):
            self.assertEqual(tuple(actual.shape), tuple(expected[name].shape), name)
            torch.testing.assert_close(actual, expected[name], rtol=1e-4, atol=1e-4,
                                       msg=f"{name} mismatch n={n} ksh={ksh} sel={sel} "
                                           f"long_axis={long_axis} edc={edc}")


if __name__ == "__main__":
    if not _NPU_READY:
        raise unittest.SkipTest("A5 NPU device is required for densify_split kernel tests")
    unittest.main()
