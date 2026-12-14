# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CBS (cube-based splatting) variant package: parallel config / runner /
strategy for the CBS backend (A5/arch35 only), mirroring `fastgs_style`.

The upstream `rasterization` package stays untouched: the render pipeline is
selected inside the single `gauss_splat.Rasterizer` via
`ConfigData.render_backend` (`--render-backend cbs`), so this package only
holds what is genuinely CBS-specific — the training config defaults, the CBS
densification strategy and the CBS loss / splats hooks.
"""
