# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# FastGS config: extends the upstream rasterization Config with the FastGS-style
# parameters. The upstream rasterization/config.py is left untouched.

from dataclasses import dataclass, field

from typing_extensions import Literal

from rasterization.config import Config
from fastgs_style.strategy import FastGSADCStrategy


@dataclass
class FastGSConfig(Config):
    # FastGS-style parameters. The field defaults ARE the FastGS recommended
    # configuration; every value can be overridden per-flag on the command line,
    # e.g. --no-fastgs-vcd --fastgs-bbox-mult 0.7 --tile-sample-ratio 0.3
    # --strategy.fastgs-prune-budget 0.3
    # FastGS-style VCD enable or not
    fastgs_vcd: bool = True
    # FastGS fidelity options
    # pixel |err| counted as "high-error" (per-view min-max normalized before thresholding)
    fastgs_err_thresh: float = 0.04
    # if > 0: gate grow by multi-view high-error COUNT >= this
    fastgs_vcd_min_count: int = 3
    # FastGS compact box: kernel-level tile-coverage shrink, scale the Mahalanobis^2 threshold
    fastgs_bbox_mult: float = 0.5
    # Tile-overlap sampling: render only ~ratio of the image tiles per train
    # step (loss/VCD compensate via the realized ratio); eval always renders full
    tile_sample_ratio: float = 0.5
    # VCP: opacity below this marks a Gaussian for periodic removal
    fastgs_vcp_opa: float = 0.1
    # VCP interval in steps (after the post phase starts); 0 disables VCP.
    # VCP reuses the VCD error accumulators, so it only fires when fastgs_vcd is on
    fastgs_vcp_every: int = 1000
    # VCP: also remove if the cycle-normalized mean error (imp_n) exceeds this
    fastgs_vcp_frac: float = 0.9
    # Post-phase start step (0 means auto, i.e. 50% of max steps). When sparse-opt or
    # VCP is on, the strategy's refine_stop_iter is clamped to this step, so
    # growth stops there and the post phase takes over.
    fastgs_post_start: int = 0
    # Post-phase optimizer gating: after densify stops (>= post_start), full
    # optimizer steps run every sparse_opt_every1 steps up to 4/3*post_start,
    # then every sparse_opt_every2 steps; a VCP step always also steps
    fastgs_sparse_opt: bool = True
    fastgs_sparse_opt_every1: int = 32
    fastgs_sparse_opt_every2: int = 64

    # Training resolution schedule. Evaluation is always full-res.
    # "full" (default): full resolution for every step (= upstream behavior, off).
    # "thirds": 1/4 for the first 1/3 steps, 1/2 for the middle 1/3, full for the last 1/3.
    # "quarter_then_full": 1/4 for the first 2/3 steps, full for the last 1/3.
    # "half_then_full": 1/2 for the first 2/3 steps, full for the last 1/3.
    # "half"/"quarter": fixed 1/2 or 1/4 for every step (probe/benchmark only).
    res_schedule: Literal["full", "thirds", "quarter_then_full", "half_then_full", "half", "quarter"] = "full"

    # ADC strategy: default to the FastGS variant (VCD growth gating + budgeted prune)
    strategy: FastGSADCStrategy = field(default_factory=FastGSADCStrategy)
