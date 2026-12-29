# fastgs_style — FastGS-Style Training Pipeline

This directory is the **FastGS-style enhanced pipeline** of `examples/train.py`: it extends the upstream native training as a parallel package (tile coverage box contraction, tile sampling, VCD densification gating, periodic pruning, sparse post phase, and training resolution scheduling). Among the three files, `rasterization/config.py` and `gsplat/strategy/adc.py` are verbatim identical to upstream; `rasterization/runner.py` only adds the `config_extra` pass-through parameter to the rendering wrapper class `ascend_rasterize_splats` (full-image rendering by default, zero changes to the original upstream call sites). When run without the switch, this package is not loaded at all.

> Named `fastgs_style` instead of `fastgs`: this package is based mainly on the techniques of the FastGS paper and also contains some self-developed extensions (such as resolution scheduling); it is not a one-to-one match with the FastGS paper.

## Directory Structure and Shared-Layer Changes

```text
fastgs_style/
├── __init__.py   *package marker: train.py routes to this package by the cfg.__class__.__module__ prefix*
├── config.py     *FastGSConfig: inherits rasterization.Config and adds the fastgs_* / res_schedule fields*
├── dataset.py    *MultiScaleDataset: inherits datasets.colmap.Dataset, multi-scale loading (scale/cache/K scaling)*
├── runner.py     *FastGSRunner: inherits rasterization.Runner and overrides train() (a copy of the upstream logic + FastGS blocks)*
├── strategy.py   *FastGSADCStrategy: inherits gsplat ADCStrategy and overrides only _grow_gs / _prune_gs*
└── README.md     *this file*
```

Shared layer (shared by both pipelines; default parameters = upstream native behavior):

| File | Change | Default Safety |
|---|---|---|
| `gauss_splat/ops/rendering.py` | `ConfigData.bbox_mult` field; `ConfigExtra(tile_sample_ratio)` optional structure | Full-image rendering when not passed |
| `examples/rasterization/runner.py` | The rendering wrapper class `ascend_rasterize_splats` adds the `config_extra` pass-through parameter | The default `ConfigExtra()` (ratio=1.0) = full-image rendering, zero changes to the original upstream call sites |
| `gauss_splat/csrc` + `kernels/flash_gaussian_build_mask` | The operator adds the `bbox_mult` Float attr (w2 = 2·bbox_mult·ln(256·op)) | bbox_mult=1.0 is bitwise equivalent to the original behavior |
| `examples/datasets/colmap.py`, `rasterization/utils.py` | No changes | — |

Assembly chain: `tyro.cli(FastGSConfig)` → `main()` selects `FastGSRunner` by `cfg.__class__.__module__` → the inherited upstream `__init__` automatically loads the FastGS strategy → the overridden `train()` takes effect.

## Quick Start

Choose one of the two switches: the command line `--fastgs` or the environment variable `FASTGS=1` (env is recommended for multi-card; see "Switch Mechanism" below). Run the following in the `examples` directory:

```bash
# Upstream native pipeline (no switch; behavior is bitwise identical to upstream)
python train.py --data_dir data/360_v2/garden --result_dir results/garden

# FastGS pipeline with all recommended default values
python train.py --fastgs --data_dir data/360_v2/garden --result_dir results/garden_fastgs
FASTGS=1 python train.py --data_dir data/360_v2/garden --result_dir results/garden_fastgs

# Override any parameter (disable a bool field with --no-x; nested strategy uses dot paths)
python train.py --fastgs \
    --data_dir data/360_v2/garden --result_dir results/garden_fastgs \
    --fastgs-bbox-mult 0.7 \
    --tile-sample-ratio 0.3 \
    --no-fastgs-vcd \
    --strategy.fastgs-prune-budget 0.3

# Resolution schedule combination (see the details below)
python train.py --fastgs --res-schedule thirds --data_dir ... --result_dir ...

# View all fields (including the fields inherited from the upstream Config), default values, and comments
python train.py --fastgs --help
```

## Switch Mechanism

- `_use_fastgs()` arbitrates only once in the parent process: it checks `FASTGS` first (case-insensitive; `1`/`true` count as true), then checks the bare `--fastgs` in argv. When both are present, env takes precedence.
- The arbitration result determines whether `tyro.cli` parses `FastGSConfig` or the upstream native `Config`. `--fastgs` itself is stripped from argv before parsing (tyro does not recognize it).
- For multi-card training, `cli()` starts child processes through `torch.multiprocessing.spawn`; a child process routes the Runner by `cfg.__class__.__module__` (passed along as cfg is pickled), independent of argv/env. Therefore `--fastgs` also works correctly in multi-card training. env is recommended because launcher scripts/schedulers may rewrite argv, and environment variables are the most robust across the wrapper chain.

## Parameter Manual (New FastGSConfig Fields)

The default values are the recommended configuration. All fields can be overridden on the command line (snake_case → kebab-case).

### Densification (VCD Related)

| Field | CLI | Default | Meaning |
|---|---|---|---|
| `fastgs_vcd` | `--fastgs-vcd` / `--no-fastgs-vcd` | `True` | Master switch for VCD (View-Coherent Densification) statistics and gating. When it is disabled, the growth gate degrades to pure gradient checks, budgeted prune degrades to full pruning, and VCP is disabled along with them |
| `fastgs_err_thresh` | `--fastgs-err-thresh` | `0.04` | Threshold for classifying a normalized pixel error as "high error" |
| `fastgs_vcd_min_count` | `--fastgs-vcd-min-count` | `3` | Growth gate: a Gaussian is allowed to clone/split only after it is classified as high error in ≥N views |

### Rendering Acceleration (Kernel + Sampling)

| Field | CLI | Default | Meaning |
|---|---|---|---|
| `fastgs_bbox_mult` | `--fastgs-bbox-mult` | `0.5` | Compact box multiplier: the kernel contracts the Gaussian tile coverage box by `w2 = 2·bbox_mult·ln(256·op)`. Value range (0.0, 1.0]; 1.0 = original behavior. Misuse only degrades quality gracefully (no garbage pixels are produced) |
| `tile_sample_ratio` | `--tile-sample-ratio` | `0.5` | Tile sampling: each training step renders only round(ratio×total tile count) tiles (**drawn by count, exact at any ratio**, for example 0.75 = 75%). The start position rotates step by step. Covering all tiles takes ⌈1/ratio⌉ steps (0.75→2 steps, 0.3→4 steps), and within every T steps each tile is rendered exactly ratio×T times. Pixels of skipped tiles are undefined; the runner automatically applies GT filling plus loss compensation debiased by the actual ratio. eval is always full-image |

### Pruning and Post Phase

| Field | CLI | Default | Meaning |
|---|---|---|---|
| `fastgs_vcp_opa` | `--fastgs-vcp-opa` | `0.1` | VCP: Gaussians whose opacity is below this value are marked for periodic deletion |
| `fastgs_vcp_every` | `--fastgs-vcp-every` | `1000` | VCP period (in steps); 0 disables VCP |
| `fastgs_vcp_frac` | `--fastgs-vcp-frac` | `0.9` | VCP: Gaussians whose normalized mean error within a period (imp_n) exceeds this value are also deleted (survivors with sustained high error) |
| `fastgs_post_start` | `--fastgs-post-start` | `0` | Post phase start step; 0 = automatic (50% of max_steps). When the post phase is enabled, the strategy's refine_stop_iter is clamped to this step (growth stops there) |
| `fastgs_sparse_opt` | `--fastgs-sparse-opt` / `--no-...` | `True` | Master switch for post-phase optimizer gating |
| `fastgs_sparse_opt_every1/2` | `--fastgs-sparse-opt-every1/2` | `32` / `64` | Full optimizer step interval in the post phase: every1 within (post_start, 4/3·post_start] and every2 afterwards; a VCP step is always accompanied by a full step |

### Strategy Sub-parameters (Nested dataclass, Dot Paths)

| Field | CLI | Default | Meaning |
|---|---|---|---|
| `strategy.fastgs_prune_budget` | `--strategy.fastgs-prune-budget` | `0.5` | budgeted prune: deletes only this fraction of the candidates per step (error-weighted sampling; high-error Gaussians are deleted first); 0.0 = off (all candidates are deleted) |

### Training Resolution Scheduling

| Field | CLI | Default | Meaning |
|---|---|---|---|
| `res_schedule` | `--res-schedule` | `full` (off) | Schedules the training image resolution by step; **eval is always full resolution**. Valid values:<br>· `full`: full resolution at every step (= upstream native behavior)<br>· `thirds`: 1/4 resolution for the first 1/3 of the steps, 1/2 for the middle 1/3, and full resolution for the last 1/3<br>· `quarter_then_full`: 1/4 for the first 2/3 of the steps and full resolution for the last 1/3<br>· `half_then_full`: 1/2 for the first 2/3 of the steps and full resolution for the last 1/3<br>· `half` / `quarter`: constant half/quarter resolution (for probing/benchmarking) |

Resolution scheduling is implemented by `MultiScaleDataset` (the `scale` parameter, `precompute_cache()` preloading, synchronized K matrix scaling, and `patch_size/scale` field-of-view compensation); `datasets/colmap.py` is unchanged. Switching scales clears the `camera_depth` depth cache and resets the VCD accumulator (statistics are self-consistent within each scale window). Note: when scheduling is enabled, the full image sets of all scales are preloaded and kept in memory (thirds keeps three copies: 1/4+1/2+full).

## Mechanism Overview

- **VCD**: at each training step, the normalized pixel error is bilinearly sampled at the Gaussian centers and accumulated across views into two signals, which are passed to the strategy through `strategy_state`: `vcd_ok` (high error in ≥N views → gated clone/split) and `vcd_imp_n` (normalized mean error → budgeted prune sampling weight). The signals count only the Gaussians actually rendered in the step (those skipped by tile sampling are excluded).
- **bbox_mult**: purely kernel-side behavior, delivered only through `ConfigData`; the loss requires no compensation.
- **Tile sampling**: delivered explicitly through `ConfigExtra`. Sampling and loss compensation (GT filling + ÷ actual ratio) are bound as a whole and appear in pairs only inside `FastGSRunner.train()`. When calling the rendering API directly, you must compensate yourself; see "Calling the Rendering API Directly" below.
- **Sparse depth supervision**: with `depth_loss` enabled, the mean disparity error is computed only over observation points whose in-image bilinear footprint was fully rendered. Zero-weight neighbors do not affect the decision. When the current step has no usable observation, the depth loss is zero. Because the average is taken over the valid observation count, this term is no longer divided by the tile sampling ratio.
- **VCP**: every `fastgs_vcp_every` steps in the post phase, Gaussians that are "nearly transparent OR persistently high-error within the period" are deleted, and then a VCD accumulation window is reopened.
- **Post phase**: from `fastgs_post_start` on, growth stops, the optimizer applies gated sparse updates by every1/every2, and VCP prunes periodically, until training ends.

## Log and Output Description

```text
[FastGS] post phase start=<step> (growth stops; sparse-opt/VCP active after)
[VCD] gaussian_ids unavailable, error stats skipped
[VCP] step <step> pruned <n> GS -><*remaining point count*>
[RES_CACHE] scale=1/<s> images=<n> precompute=<*elapsed time*>s
[RES_SCHEDULE] step=<step> scale=1/<s>
```

- `[FastGS]`: printed once when the post phase start is determined (rank 0).
- `[VCD]`: warns once when the arch22 kernel does not produce `gaussian_ids` (error statistics are skipped; full functionality is A5 only).
- `[VCP]`: prints the number of deletions and the remaining point count at each periodic prune.
- `[RES_CACHE]`: the preloading elapsed time of each non-1-scale dataset before training starts.
- `[RES_SCHEDULE]`: printed at each scale switch (a VCD accumulator reset happens at the same time).

The progress bar additionally shows `res=1/<scale>`; TensorBoard logs `train/res_scale`; `stats json` records the `res_scale` field. The other `[GS]` / `[DENSIFY]` / `[E2E]` logs mean the same as in the upstream native pipeline (see `examples/README.md`).

## Equivalence Guarantees with the Baseline

- Without `--fastgs`: the fastgs_style package is not loaded, and no fastgs fields appear on the command line.
- With `--fastgs` but all fields at their defaults: `bbox_mult=0.5`, `tile_sample_ratio=0.5`, and VCD/VCP enabled are the **recommended configuration** (not the upstream native behavior). To "enable the switch yet remain bitwise equivalent to the upstream native implementation", explicitly pass `--fastgs-bbox-mult 1.0 --tile-sample-ratio 1.0 --no-fastgs-vcd --no-fastgs-sparse-opt --fastgs-vcp-every 0 --res-schedule full`.

## Calling the Rendering API Directly (Advanced)

The `rasterize()` of `gauss_splat` and the `ascend_rasterize_splats()` of the rendering wrapper class are exposed. Tile sampling is optional:

```python
from gauss_splat import ConfigData, ConfigExtra

renders, depths, alphas, info = rasterizer.rasterize(
    gs, camera, config=ConfigData(..., bbox_mult=0.5),
    config_extra=ConfigExtra(tile_sample_ratio=0.5),
)
```

Contract: pixels of skipped tiles after sampling are **undefined**. The caller must read `info["tile_sample_mask"]` and `info["tile_sample_ratio_eff"]` and apply GT filling plus debiasing itself (see the loss block in `runner.py`). `bbox_mult` lives only on `ConfigData`; misuse produces no garbage pixels and requires no compensation.

## NPU Environment Rebuild Reminder

This package involves kernel changes (the `bbox_mult` attr of `flash_gaussian_build_mask`). After the code is synced to the device side, rebuild the operator package and the gauss_splat extension (`bash build.sh` / `build.sh --a5`) before running.
