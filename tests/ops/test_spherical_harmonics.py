# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Adapted from
# https://github.com/nerfstudio-project/gsplat
# Licensed under the Apache License, Version 2.0 (the "License");	 
# you may not use this file except in compliance with the License.	 
# You may obtain a copy of the License at	 
#	 
#     http://www.apache.org/licenses/LICENSE-2.0	 
# 
# Unless required by applicable law or agreed to in writing, software 
# distributed under the License is distributed on an "AS IS" BASIS, 
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. 
# See the License for the specific language governing permissions and 
# limitations under the License.

import unittest
from collections import namedtuple
import struct
import random
from typing import Optional, Tuple
from typing_extensions import Literal, assert_never

import numpy as np
import torch
import torch_npu
import torch.nn.functional as F
from torch import Tensor
from torch_npu.testing.testcase import TestCase, run_tests

from gauss_splat import gsplat_c, spherical_harmonics

torch.npu.set_device('npu:0')
torch.set_printoptions(sci_mode=False)
np.set_printoptions(threshold=np.inf)

option = {}
option['ACL_OP_DEBUG_LEVEL'] = 1
torch.npu.set_option(option)

ExecResults = namedtuple('ExecResults', ['output'])
Inputs = namedtuple('Inputs', ['dirs', 'coeffs'])


def _eval_sh_bases_fast(basis_dim: int, dirs: Tensor):
    """
    Evaluate spherical harmonics bases at unit direction for high orders
    using approach described by
    Efficient Spherical Harmonic Evaluation, Peter-Pike Sloan, JCGT 2013
    https://jcgt.org/published/0002/02/06/


    :param basis_dim: int SH basis dim. Currently, only 1-25 square numbers supported
    :param dirs: torch.Tensor (..., 3) unit directions

    :return: torch.Tensor (..., basis_dim)

    See reference C++ code in https://jcgt.org/published/0002/02/06/code.zip
    """
    result = torch.empty(
        (*dirs.shape[:-1], basis_dim), dtype=dirs.dtype, device=dirs.device
    )

    result[..., 0] = 0.2820947917738781

    if basis_dim <= 1:
        return result

    x, y, z = dirs.unbind(-1)

    ftmp_a = -0.48860251190292
    result[..., 2] = -ftmp_a * z
    result[..., 3] = ftmp_a * x
    result[..., 1] = ftmp_a * y

    if basis_dim <= 4:
        return result

    z2 = z * z
    ftmp_b = -1.092548430592079 * z
    ftmp_a = 0.5462742152960395
    fc_1 = x * x - y * y
    fs_1 = 2 * x * y
    result[..., 6] = 0.9461746957575601 * z2 - 0.3153915652525201
    result[..., 7] = ftmp_b * x
    result[..., 5] = ftmp_b * y
    result[..., 8] = ftmp_a * fc_1
    result[..., 4] = ftmp_a * fs_1

    if basis_dim <= 9:
        return result

    ftmp_c = -2.285228997322329 * z2 + 0.4570457994644658
    ftmp_b = 1.445305721320277 * z
    ftmp_a = -0.5900435899266435
    fc_2 = x * fc_1 - y * fs_1
    fs_2 = x * fs_1 + y * fc_1
    result[..., 12] = z * (1.865881662950577 * z2 - 1.119528997770346)
    result[..., 13] = ftmp_c * x
    result[..., 11] = ftmp_c * y
    result[..., 14] = ftmp_b * fc_1
    result[..., 10] = ftmp_b * fs_1
    result[..., 15] = ftmp_a * fc_2
    result[..., 9] = ftmp_a * fs_2

    if basis_dim <= 16:
        return result

    ftmp_d = z * (-4.683325804901025 * z2 + 2.007139630671868)
    ftmp_c = 3.31161143515146 * z2 - 0.47308734787878
    ftmp_b = -1.770130769779931 * z
    ftmp_a = 0.6258357354491763
    fc_3 = x * fc_2 - y * fs_2
    fs_3 = x * fs_2 + y * fc_2
    result[..., 20] = 1.984313483298443 * z2 * (
        1.865881662950577 * z2 - 1.119528997770346
    ) + -1.006230589874905 * (0.9461746957575601 * z2 - 0.3153915652525201)
    result[..., 21] = ftmp_d * x
    result[..., 19] = ftmp_d * y
    result[..., 22] = ftmp_c * fc_1
    result[..., 18] = ftmp_c * fs_1
    result[..., 23] = ftmp_b * fc_2
    result[..., 17] = ftmp_b * fs_2
    result[..., 24] = ftmp_a * fc_3
    result[..., 16] = ftmp_a * fs_3
    return result


def _spherical_harmonics(
    degrees_to_use: int,
    dirs: torch.Tensor,  # [..., 3]
    coeffs: torch.Tensor,  # [..., K, 3]
):
    """Pytorch implementation of `gsplat.cuda._wrapper.spherical_harmonics()`."""
    assert (degrees_to_use + 1) ** 2 <= coeffs.shape[-2], coeffs.shape
    batch_dims = dirs.shape[:-1]
    assert dirs.shape == batch_dims + (3,), dirs.shape
    assert (
        (len(coeffs.shape) == len(batch_dims) + 2)
        and coeffs.shape[:-2] == batch_dims
        and coeffs.shape[-1] == 3
    ), coeffs.shape
    dirs = F.normalize(dirs, p=2, dim=-1)
    num_bases = (degrees_to_use + 1) ** 2
    bases = torch.zeros_like(coeffs[..., 0])
    bases[..., :num_bases] = _eval_sh_bases_fast(num_bases, dirs)
    return (bases[..., None] * coeffs).sum(dim=-2)


@unittest.skipUnless(getattr(gsplat_c, "use_arch35", False), "requires arch35 kernels")
class TestDirectionFloor(TestCase):
    """Check the arch35 direction normalization contract."""

    def test_normalization_floor(self) -> None:
        """Compare colors and both gradients at and around the norm floor."""
        # Below eps the denominator is constant. At eps the norm contributes
        # to the derivative, as in torch.nn.functional.normalize.
        dirs = torch.zeros(1, 3, 5, dtype=torch.float32)
        dirs[0, 0] = torch.tensor([0., 5e-13, -5e-13, 1e-12, 2e-12])
        dirs.requires_grad_()
        coeffs = torch.zeros(1, 4, 3, 5, dtype=torch.float32)
        coeffs[:, 3] = 1.
        coeffs.requires_grad_()
        expected = _spherical_harmonics(
            1, dirs.transpose(1, 2), coeffs.permute(0, 3, 1, 2),
        )
        expected = expected.transpose(1, 2)
        ref_dirs, ref_coeffs = torch.autograd.grad(expected.sum(), (dirs, coeffs))

        x = dirs.detach().npu().requires_grad_()
        c = coeffs.detach().npu().requires_grad_()
        actual = spherical_harmonics(1, x, c)
        grad_dirs, grad_coeffs = torch.autograd.grad(
            actual, (x, c), torch.ones_like(actual),
        )
        torch.testing.assert_close(actual.cpu(), expected.detach())
        torch.testing.assert_close(grad_dirs.cpu(), ref_dirs, rtol=2e-5, atol=1e-5)
        torch.testing.assert_close(grad_coeffs.cpu(), ref_coeffs, rtol=2e-5, atol=1e-5)


class TestSphericalHarmonicsForward(TestCase):
    def setUp(self):
        self.test_cases = [
            [4, 3872],
            [3, 21983],
            [5, 89210],
            [1, 119987],
            [6, 40000],
            # Small / non-multiple-of-ALIGN_VALUE task counts exercise the tail path,
            # which previously copied the padded (aligned) length and went out of bounds.
            [1, 1],
            [1, 2],
            [1, 3],
            [1, 7],
            [1, 8],
            [1, 9],
            [2, 17],
        ]
        self.test_results = self.gen_results()

    def gen_inputs(self, shape):
        batch_size, task_num = shape
        k = random.randint(0, 5)

        # Pure channel-first layout: dirs [B,3,N], coeffs [B,K,3,N].
        dirs = torch.rand(batch_size, 3, task_num).float()
        coeffs0 = torch.rand(batch_size, k + 1, 3, task_num).float()
        coeffs1 = torch.rand(batch_size, k + 4, 3, task_num).float()
        coeffs2 = torch.rand(batch_size, k + 9, 3, task_num).float()
        coeffs3 = torch.rand(batch_size, k + 16, 3, task_num).float()
        coeffs4 = torch.rand(batch_size, k + 25, 3, task_num).float()

        return Inputs(dirs, coeffs0), Inputs(dirs, coeffs1), \
               Inputs(dirs, coeffs2), Inputs(dirs, coeffs3), Inputs(dirs, coeffs4)

    def gen_results(self):
        test_results = []
        for test_case in self.test_cases:
            inputs0, inputs1, inputs2, inputs3, inputs4 = self.gen_inputs(test_case)
            cpu_results0 = self.cpu_to_exec(inputs0, 0)
            npu_results0 = self.npu_to_exec(inputs0, 0)
            test_results.append((cpu_results0, npu_results0))

            cpu_results1 = self.cpu_to_exec(inputs1, 1)
            npu_results1 = self.npu_to_exec(inputs1, 1)
            test_results.append((cpu_results1, npu_results1))

            cpu_results2 = self.cpu_to_exec(inputs2, 2)
            npu_results2 = self.npu_to_exec(inputs2, 2)
            test_results.append((cpu_results2, npu_results2))

            cpu_results3 = self.cpu_to_exec(inputs3, 3)
            npu_results3 = self.npu_to_exec(inputs3, 3)
            test_results.append((cpu_results3, npu_results3))

            cpu_results4 = self.cpu_to_exec(inputs4, 4)
            npu_results4 = self.npu_to_exec(inputs4, 4)
            test_results.append((cpu_results4, npu_results4))
        return test_results

    def cpu_to_exec(self, inputs, degree):
        dirs = inputs.dirs
        coeffs = inputs.coeffs

        # Convert CF -> N-first for the PyTorch reference, then return CF.
        output = _spherical_harmonics(
            degree, dirs.permute(0, 2, 1), coeffs.permute(0, 3, 1, 2)
        )

        return ExecResults(
            output=output.permute(0, 2, 1).detach().float()
        )

    def npu_to_exec(self, inputs, degree):
        dirs = inputs.dirs.npu()
        coeffs = inputs.coeffs.npu()

        output = spherical_harmonics(
            degree, dirs, coeffs
        )
        
        return ExecResults(
            output=output.detach().float()
        )

    def test_spherical_harmonics_forward(self):
        for cpu_results, npu_results in self.test_results:
            self.assertRtolEqual(cpu_results.output.cpu().numpy(), npu_results.output.cpu().numpy())

    def test_spherical_harmonics_repeated_call_is_stable(self):
        # The A5 degree 1-4 tail path used to read/write past the padded task range, so
        # the same input could produce different results depending on the memory layout.
        torch.manual_seed(0)
        dirs = torch.randn(1, 3, 2)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        coeffs = torch.randn(1, 4, 3, 2)
        out1 = spherical_harmonics(1, dirs.npu(), coeffs.npu()).cpu().numpy()
        out2 = spherical_harmonics(1, dirs.npu(), coeffs.npu()).cpu().numpy()
        self.assertRtolEqual(out1, out2, prec=0.0)

if __name__ == "__main__":
    run_tests()