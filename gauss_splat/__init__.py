# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

__all__ = [
    "projection_three_dims_gaussian_fused",
    "color_exposure",
    "calc_render",
    "gaussian_sort",
    "get_render_schedule_cpp",
    "spherical_harmonics",
    "sh_preprocess",
    "flash_gaussian_build_mask",
    "gaussian_filter",
    "GaussianData",
    "CameraData",
    "ConfigData",
    "ConfigExtra",
    "Rasterizer",
    "fused_ssim",
        "fused_adam_multi_lr_step_batch",
    "NpuFusedAdamMultiLrOptimizer",
    # CBS (cube-based splatting) APIs, A5/arch35 only.
    "has_cbs_support",
    "cube_based_splatting",
    "projection_three_dims_gaussian_fused_cbs",
    "sh_preprocess_cbs",
    "spherical_harmonics_cbs",
    "gaussian_filter_cbs",
    "fused_weight_loss",
    "get_batch_render_schedule_cpp",
    "get_row_render_schedule_cpp",
]

import os
import torch
import gauss_splat.gsplat_c as _C
from gauss_splat.gsplat_c import _init_op_api_so_path

from .ops.projection_three_dims_gaussian_fused import projection_three_dims_gaussian_fused
from .ops.color_exposure import color_exposure
from .ops.calc_render import calc_render
from .ops.gaussian_sort import gaussian_sort
from .ops.get_render_schedule import get_render_schedule_cpp
from .ops.spherical_harmonics import spherical_harmonics
from .ops.sh_preprocess import sh_preprocess
from .ops.flash_gaussian_build_mask import flash_gaussian_build_mask
from .ops.gaussian_filter import gaussian_filter
from .ops.rendering import GaussianData
from .ops.rendering import CameraData
from .ops.rendering import ConfigData
from .ops.rendering import ConfigExtra
from .ops.rendering import Rasterizer
from .ops.fused_ssim import fused_ssim
from .ops.fused_adam_multi_lr import fused_adam_multi_lr_step_batch, NpuFusedAdamMultiLrOptimizer

# CBS (cube-based splatting) ops: migrated from cann-recipes-spatial-intelligence.
# The underlying aclnn kernels are A5/arch35 only; on A2/A3 builds these Python
# wrappers still import but any C++ call will fail, so guard with has_cbs_support().
from .ops.cube_based_splatting import cube_based_splatting
from .ops.projection_three_dims_gaussian_fused_cbs import projection_three_dims_gaussian_fused_cbs
from .ops.sh_preprocess_cbs import sh_preprocess as sh_preprocess_cbs
from .ops.spherical_harmonics_cbs import spherical_harmonics as spherical_harmonics_cbs
from .ops.gaussian_filter_cbs import gaussian_filter_cbs
from .ops.fused_weight_loss import fused_weight_loss
from .ops.get_batch_render_schedule import get_batch_render_schedule_cpp
from .ops.get_row_render_schedule import get_row_render_schedule_cpp


def has_cbs_support() -> bool:
    """True when the loaded extension was built with the CBS (A5/arch35) ops."""
    return bool(getattr(_C, "has_cbs", False))


def _set_env():
    use_arch35 = getattr(_C, "use_arch35", False)
    gauss_splat_root = os.path.dirname(os.path.abspath(__file__))
    gauss_splat_opp_path = os.path.join(gauss_splat_root, "packages", "vendors", "customize_arch35" if use_arch35 else "customize")
    ascend_custom_opp_path = os.environ.get("ASCEND_CUSTOM_OPP_PATH")
    ascend_custom_opp_path = (
        gauss_splat_opp_path
        if not ascend_custom_opp_path
        else gauss_splat_opp_path + ":" + ascend_custom_opp_path
    )
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = ascend_custom_opp_path
    gauss_splat_op_api_so_path = os.path.join(gauss_splat_opp_path, "op_api", "lib", "libcust_opapi_arch35.so" if use_arch35 else "libcust_opapi.so")
    _init_op_api_so_path(gauss_splat_op_api_so_path)

_set_env()