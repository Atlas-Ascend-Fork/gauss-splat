# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Direct C++ extension entry validation for spherical harmonics (issue #93).

These cases call ``gauss_splat.gsplat_c`` directly (bypassing the Python
autograd wrapper, which already checks ``0 <= degree <= 4``) so the Host-side
guards in ``gauss_splat/csrc`` are actually exercised.
"""

import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

from gauss_splat.gsplat_c import spherical_harmonics_bwd, spherical_harmonics_forward

torch.npu.set_device('npu:0')


def _npu(shape):
    return torch.rand(shape, dtype=torch.float32, device='npu')


class TestSphericalHarmonicsEntryValidation(TestCase):
    # ------------------------- forward -------------------------
    def test_forward_valid(self):
        dirs, coeffs = _npu((1, 3, 16)), _npu((1, 1, 3, 16))
        out = spherical_harmonics_forward(dirs, coeffs, 0).cpu()  # sync while inputs alive
        self.assertEqual(tuple(out.shape), (1, 3, 16))

    def test_forward_valid_degree4(self):
        dirs, coeffs = _npu((1, 3, 16)), _npu((1, 25, 3, 16))
        out = spherical_harmonics_forward(dirs, coeffs, 4).cpu()
        self.assertEqual(tuple(out.shape), (1, 3, 16))

    def test_forward_reject_negative_degree(self):
        self._expect_error(lambda: spherical_harmonics_forward(_npu((1, 3, 16)), _npu((1, 1, 3, 16)), -2))

    def test_forward_reject_degree_too_large(self):
        self._expect_error(lambda: spherical_harmonics_forward(_npu((1, 3, 16)), _npu((1, 36, 3, 16)), 5))

    def test_forward_reject_batch_mismatch(self):
        self._expect_error(lambda: spherical_harmonics_forward(_npu((2, 3, 16)), _npu((1, 1, 3, 16)), 0))

    def test_forward_reject_gaussian_mismatch(self):
        self._expect_error(lambda: spherical_harmonics_forward(_npu((1, 3, 16)), _npu((1, 1, 3, 8)), 0))

    # ------------------------- backward -------------------------
    def test_backward_valid(self):
        dirs, coeffs, v_colors = _npu((1, 3, 16)), _npu((1, 1, 3, 16)), _npu((1, 3, 16))
        v_dirs, v_coeffs = spherical_harmonics_bwd(dirs, coeffs, v_colors, 0)
        v_dirs, v_coeffs = v_dirs.cpu(), v_coeffs.cpu()  # sync while inputs alive
        self.assertEqual(tuple(v_dirs.shape), (1, 3, 16))
        self.assertEqual(tuple(v_coeffs.shape), (1, 1, 3, 16))

    def test_backward_reject_negative_degree(self):
        self._expect_error(lambda: spherical_harmonics_bwd(
            _npu((1, 3, 16)), _npu((1, 1, 3, 16)), _npu((1, 3, 16)), -2))

    def test_backward_reject_batch_mismatch(self):
        self._expect_error(lambda: spherical_harmonics_bwd(
            _npu((2, 3, 16)), _npu((1, 1, 3, 16)), _npu((2, 3, 16)), 0))

    def test_backward_reject_gaussian_mismatch(self):
        self._expect_error(lambda: spherical_harmonics_bwd(
            _npu((1, 3, 16)), _npu((1, 1, 3, 8)), _npu((1, 3, 16)), 0))

    def test_backward_reject_vcolors_batch_mismatch(self):
        self._expect_error(lambda: spherical_harmonics_bwd(
            _npu((1, 3, 16)), _npu((1, 1, 3, 16)), _npu((2, 3, 16)), 0))

    def test_backward_reject_vcolors_gaussian_mismatch(self):
        self._expect_error(lambda: spherical_harmonics_bwd(
            _npu((1, 3, 16)), _npu((1, 1, 3, 16)), _npu((1, 3, 8)), 0))

    def _expect_error(self, fn):
        with self.assertRaises(RuntimeError):
            fn()


if __name__ == "__main__":
    run_tests()
