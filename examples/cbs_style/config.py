# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# CBS config: extends the A5 (arch35) config with the CBS backend defaults.
# Selected by `--render-backend cbs` in `train.py`; the upstream
# rasterization/config.py is left untouched.

from dataclasses import dataclass, field
from typing import Annotated

from typing_extensions import Literal
from tyro.conf import Suppress

from gauss_splat import has_cbs_support
from rasterization.config import Arch35Config, INIT_OPA_CBS, TILE_SIZE_CBS
from cbs_style.strategy import CBSADCStrategy


@dataclass
class CBSConfig(Arch35Config):
    """Config for the CBS (cube-based splatting) backend, A5/arch35 only.

    CBS uses tile_size 16 and initial opacity 1.0 (fixed by the reference
    pipeline); the densification recipe below is propagated into
    `strategy` by `Config._apply_densify_to_strategy`, so the top-level
    defaults must match the CBS strategy defaults.
    """

    # Render backend: CBS pipeline inside the single gauss_splat.Rasterizer.
    render_backend: Literal["3dgs", "cbs"] = "cbs"
    # CBS renders with 16x16 tiles.
    tile_size: int = TILE_SIZE_CBS
    # CBS reference initial opacity.
    init_opa: float = INIT_OPA_CBS
    # CBS densification recipe (short refine window, 600k GS cap).
    refine_start_iter: int = 3_000
    refine_stop_iter: int = 5_000
    cap_max: Annotated[int, Suppress] = 600_000
    # CBS densification strategy (top-k gradient budget + screen-space prune).
    strategy: CBSADCStrategy = field(default_factory=CBSADCStrategy)

    def check_sanity(self):
        if not has_cbs_support():
            raise RuntimeError(
                "CBS backend requires an A5 (arch35) build of gauss_splat: "
                "gauss_splat.has_cbs_support() is False.")
        if self.use_mask:
            # cube_based_splatting has no alpha output, so the mask losses
            # (which supervise the rendered alpha) cannot be computed.
            raise RuntimeError("--use-mask is unsupported on the CBS backend")
        super().check_sanity()
