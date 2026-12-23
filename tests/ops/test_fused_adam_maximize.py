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
import torch_npu

from gauss_splat import NpuFusedAdamMultiLrOptimizer, gsplat_c


@pytest.mark.skipif(
    not torch.npu.is_available() or not getattr(gsplat_c, "use_arch35", False),
    reason="The fused Adam operator requires an Ascend A5 build and device",
)
@pytest.mark.parametrize("default_maximize", [False, True])
def test_fused_adam_respects_maximize(default_maximize):
    initial = torch.tensor([1.0, -2.0, 3.0])
    cpu = [torch.nn.Parameter(initial.clone()) for _ in range(2)]
    npu = [torch.nn.Parameter(initial.npu()) for _ in range(2)]

    def groups(params):
        return [
            {"params": [params[0]]},
            {"params": [params[1]], "maximize": not default_maximize, "lr": 0.02},
        ]

    options = {"lr": 0.1, "maximize": default_maximize, "weight_decay": 0.05}
    cpu_optimizer = torch.optim.Adam(groups(cpu), **options)
    npu_optimizer = NpuFusedAdamMultiLrOptimizer(groups(npu), **options)
    for step in range(1, 4):
        grad = torch.tensor([1.0, 2.0, -3.0]) * step
        for cpu_param, npu_param in zip(cpu, npu):
            cpu_param.grad = grad.clone()
            npu_param.grad = grad.npu()
        cpu_optimizer.step()
        npu_optimizer.step()

        for cpu_param, npu_param in zip(cpu, npu):
            torch.testing.assert_close(npu_param.detach().cpu(), cpu_param.detach())
            torch.testing.assert_close(npu_param.grad.cpu(), cpu_param.grad)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    npu_optimizer.state[npu_param][key].cpu(), cpu_optimizer.state[cpu_param][key]
                )
