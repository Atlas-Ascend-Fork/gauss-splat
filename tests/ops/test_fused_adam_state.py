# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
import torch_npu  # noqa: F401

import gauss_splat
from gauss_splat import NpuFusedAdamMultiLrOptimizer


@pytest.mark.skipif(
    not torch.npu.is_available() or not getattr(gauss_splat.gsplat_c, "use_arch35", False),
    reason="FusedAdamMultiLr requires an A5 build",
)
@pytest.mark.parametrize("replace", [False, True])
def test_empty_state_before_first_update(replace):
    param = torch.nn.Parameter(torch.ones(8, device="npu"))
    optimizer = NpuFusedAdamMultiLrOptimizer([param], lr=0.01)
    state = optimizer.state[param]
    if replace:
        # The densification strategy moves even an empty state to the replacement.
        del optimizer.state[param]
        param = torch.nn.Parameter(torch.ones(16, device="npu"))
        optimizer.param_groups[0]["params"] = [param]
        optimizer.state[param] = state

    reference = torch.nn.Parameter(param.detach().cpu())
    adam = torch.optim.Adam([reference], lr=0.01)
    for step, value in enumerate((1.0, -0.5), start=1):
        reference.grad = torch.full_like(reference, value)
        param.grad = reference.grad.npu()
        adam.step()
        optimizer.step()
        assert optimizer.state[param] is state
        assert state["step"] == step
        torch.testing.assert_close(param.cpu(), reference)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(state[key].cpu(), adam.state[reference][key])
