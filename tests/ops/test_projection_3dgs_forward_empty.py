# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
import torch_npu  # noqa: F401
from torch_npu.testing.testcase import TestCase, run_tests

from gauss_splat import gsplat_c


class TestProjection3DGSForwardEmpty(TestCase):
    def test_empty_and_single_gaussian(self):
        torch.npu.set_device(0)
        for gaussian_num in (0, 1):
            with self.subTest(gaussian_num=gaussian_num):
                means = torch.zeros((1, 3, gaussian_num), dtype=torch.float32, device="npu:0")
                covars = torch.zeros((1, 3, 3, gaussian_num), dtype=torch.float32, device="npu:0")
                opacities = torch.zeros((1, gaussian_num), dtype=torch.float32, device="npu:0")
                viewmats = torch.eye(4, dtype=torch.float32, device="npu:0").reshape(1, 1, 4, 4)
                ks = torch.eye(3, dtype=torch.float32, device="npu:0").reshape(1, 1, 3, 3)
                outputs = [
                    torch.empty((1, 1, 2, gaussian_num), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 1, gaussian_num), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 3, gaussian_num), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 1, gaussian_num), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 1, gaussian_num), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 2, gaussian_num), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 3, gaussian_num), dtype=torch.float32, device="npu:0"),
                ]

                result = gsplat_c.projection_three_dims_gaussian_forward(
                    means, covars, opacities, viewmats, ks, None, None,
                    64, 64, 0.3, False, "pinhole", outputs)
                torch.npu.synchronize()

                self.assertEqual(len(result), 7)
                for actual, expected in zip(result, outputs):
                    self.assertEqual(actual.shape, expected.shape)

    def test_invalid_means_layout_is_rejected(self):
        torch.npu.set_device(0)
        for means_shape in ((1, 1), (1, 2, 1)):
            with self.subTest(means_shape=means_shape):
                means = torch.zeros(means_shape, dtype=torch.float32, device="npu:0")
                covars = torch.zeros((1, 3, 3, 1), dtype=torch.float32, device="npu:0")
                opacities = torch.zeros((1, 1), dtype=torch.float32, device="npu:0")
                viewmats = torch.eye(4, dtype=torch.float32, device="npu:0").reshape(1, 1, 4, 4)
                ks = torch.eye(3, dtype=torch.float32, device="npu:0").reshape(1, 1, 3, 3)
                outputs = [
                    torch.empty((1, 1, 2, 1), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 1, 1), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 3, 1), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 1, 1), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 1, 1), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 2, 1), dtype=torch.float32, device="npu:0"),
                    torch.empty((1, 1, 3, 1), dtype=torch.float32, device="npu:0"),
                ]

                with self.assertRaises(RuntimeError):
                    gsplat_c.projection_three_dims_gaussian_forward(
                        means, covars, opacities, viewmats, ks, None, None,
                        64, 64, 0.3, False, "pinhole", outputs)


if __name__ == "__main__":
    run_tests()
