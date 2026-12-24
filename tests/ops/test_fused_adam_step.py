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
@pytest.mark.parametrize("count", [1, 65])
def test_rejected_chunk_does_not_advance_step(count):
    params = [torch.nn.Parameter(torch.ones(4, device="npu")) for _ in range(count)]
    invalid = torch.nn.Parameter(torch.ones(4, device="npu", dtype=torch.float16))
    optimizer = NpuFusedAdamMultiLrOptimizer([*params, invalid], lr=0.1)
    for param in [*params, invalid]:
        param.grad = torch.ones_like(param)

    with pytest.raises(RuntimeError, match="float32 tensor expected"):
        optimizer.step()

    # The first chunk of 64 may have completed before validation rejected the next one.
    invalid.grad = None
    optimizer.step()
    for index, param in enumerate(params):
        steps = 2 if count > 64 and index < 64 else 1
        torch.testing.assert_close(param.cpu(), torch.full((4,), 1.0 - 0.1 * steps))
        assert optimizer.state[param]["step"] == steps
    assert optimizer.state[invalid]["step"] == 0
