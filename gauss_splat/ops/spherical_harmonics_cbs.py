# coding=utf-8
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
import torch_npu
from torch.autograd import Function
import torch.nn.functional as F

import gauss_splat.gsplat_c as _C

import os
import numpy as np

def load_npu_tensor(name, dtype=torch.float):
    file_path = os.path.join("/home/m00946842", f"{name}.npy")
    data = np.load(file_path)
    return torch.from_numpy(data)

class SphericalHarmonicsForward(Function):
    @staticmethod
    def forward(ctx,
                degrees_to_use: int,
                dirs: torch.Tensor,
                coeffs: torch.Tensor,
                output: torch.Tensor):
        if degrees_to_use > 4 or degrees_to_use < 0:
            raise ValueError("Spherical harmonics order should be 0 ~ 4, but got degrees which is not supported.")
        ctx.save_for_backward(dirs, coeffs)
        ctx.degree = degrees_to_use
        output = _C.spherical_harmonics_forward_cbs(
            dirs,
            coeffs,
            degrees_to_use,
            output
        )
        return output

    @staticmethod
    def backward(ctx, *args):
        v_colors = args[0]
        dirs, coeffs = ctx.saved_tensors
        degree = ctx.degree
        v_dirs, v_coeffs = _C.spherical_harmonics_bwd(
                dirs,
                coeffs,
                v_colors,
                degree
        )
        # exit(0)
        return None, v_dirs, v_coeffs, None

spherical_harmonics = SphericalHarmonicsForward.apply

