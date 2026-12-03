# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

UTILS = Path(__file__).resolve().parents[2] / "examples/gsplat/utils.py"
SPEC = importlib.util.spec_from_file_location("gsplat_ply_utils", UTILS)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("invalid_attribute", ["means", "colors", None])
def test_ply_keeps_surviving_vertex_color(tmp_path, invalid_attribute):
    splats = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.tensor([[1.0, 2, 3], [4.0, 5, 6]])),
            "scales": torch.nn.Parameter(torch.zeros(2, 3)),
            "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]] * 2)),
            "opacities": torch.nn.Parameter(torch.zeros(2)),
            "sh": torch.nn.Parameter(torch.zeros(2, 4, 3)),
        }
    )
    colors = torch.tensor([[0.1, 0.2, 0.3], [0.8, 0.7, 0.6]])
    if invalid_attribute == "means":
        with torch.no_grad():
            splats["means"][0, 0] = float("nan")
    elif invalid_attribute == "colors":
        colors[0, 0] = float("inf")
    output = tmp_path / "scene.ply"
    with pytest.warns(DeprecationWarning):
        MODULE.save_ply(splats, str(output), colors)
    header, data = output.read_bytes().split(b"end_header\n", 1)
    rows = np.frombuffer(data, dtype="<f4").reshape(-1, 17)
    keep = [1] if invalid_attribute else [0, 1]
    assert ("element vertex " + str(len(keep))).encode() in header
    np.testing.assert_allclose(rows[:, :3], splats["means"].detach().numpy()[keep])
    np.testing.assert_allclose(
        rows[:, 6:9], (colors.numpy()[keep] - 0.5) / 0.2820947917738781, rtol=1e-6
    )
