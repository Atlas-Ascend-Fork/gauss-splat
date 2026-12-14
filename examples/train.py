# coding=utf-8
# Adapted from
# https://github.com/nerfstudio-project/gsplat/blob/main/examples/simple_trainer.py
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

import json
import os
import sys

import tyro
import torch
import torch_npu

from gsplat.distributed import cli
from rasterization.config import Arch22Config, Arch35Config, Config
from rasterization.runner import Runner, is_arch35


def _use_fastgs() -> bool:
    """FastGS switch: `--fastgs` flag or `FASTGS=1` env.

    The env var is the recommended form for multi-NPU runs: `cli()` spawns
    child processes via torch.multiprocessing.spawn, which re-imports this
    module in each child; env vars are inherited by children, argv is not.
    """
    if os.environ.get("FASTGS", "0").lower() in ("1", "true"):
        return True
    return "--fastgs" in sys.argv


def _use_cbs() -> bool:
    """CBS switch: `--render-backend cbs` (or `--render-backend=cbs`).

    tyro parses the config class chosen by `select_config_cls`, so the backend
    flag must be peeked from argv before parsing (same pattern as `--fastgs`).
    """
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg == "--render-backend" and i + 1 < len(argv):
            return argv[i + 1] == "cbs"
        if arg.startswith("--render-backend="):
            return arg.split("=", 1)[1] == "cbs"
    return False


def migrate_legacy_splats(splats):
    """Migrate legacy checkpoint keys to the current single-parameter schema.

    - sh0/shN -> sh (old 3DGS split SH)
    """
    if "sh" not in splats and "sh0" in splats and "shN" in splats:
        splats["sh"] = torch.cat([splats.pop("sh0"), splats.pop("shN")], dim=1)
    return splats


def _init_missing_key(key, runner, loaded, current_layout_keys):
    """Initialize a splat key that is absent from the checkpoint."""
    # Already in the runner's current layout; do not convert again.
    loaded[key] = runner.splats[key].data.detach().clone()
    current_layout_keys.add(key)
    print(f"  [ckpt] key '{key}' not in checkpoint, using init value", flush=True)


def _load_checkpoint_splats(cfg, runner):
    """Load checkpoint splats into the runner and return the checkpoint step."""
    from rasterization.utils import to_channel_first

    ckpts = [
        torch.load(file, map_location=runner.device, weights_only=True)
        for file in cfg.ckpt
    ]
    # Checkpoints are always saved in N-first [N,D]/[N,K,3] format.
    # Backward compatibility for older sh0/shN schemas.
    for ckpt in ckpts:
        migrate_legacy_splats(ckpt["splats"])

    loaded = {}
    current_layout_keys = set()
    for key in runner.splats.keys():
        if key in ckpts[0]["splats"]:
            loaded[key] = torch.cat([ckpt["splats"][key] for ckpt in ckpts], dim=0)
        else:
            _init_missing_key(key, runner, loaded, current_layout_keys)

    if cfg.is_channel_first:
        for key in list(loaded.keys()):
            if key not in current_layout_keys:
                loaded[key] = to_channel_first({key: loaded[key]})[key]

    for key, value in loaded.items():
        # Assign .data (not a new Parameter) so registered gradient hooks
        # (e.g. the SH high-order /20 hook) survive checkpoint loading.
        runner.splats[key].data = value.to(runner.device)
    return ckpts[0]["step"]


def main(local_rank: int, world_rank, world_size: int, cfg: Config):
    # Select the runner from the config type itself (not the switch), so that
    # mp.spawn children resolve correctly regardless of argv re-evaluation.
    if cfg.__class__.__module__.startswith("fastgs_style"):
        from fastgs_style.runner import FastGSRunner
        runner_cls = FastGSRunner
    elif cfg.__class__.__module__.startswith("cbs_style"):
        from cbs_style.runner import CBSRunner
        runner_cls = CBSRunner
    else:
        runner_cls = Runner
    runner = runner_cls(local_rank, world_rank, world_size, cfg)
    torch_npu.npu.synchronize()

    # ===== [Profiling 修改] 开始：端到端耗时采集（对齐 cbs_MetaGaussianSplat） =====
    # Time span of `fn` (device-side elapsed time between two NPU events, in seconds).
    def time_span(fn):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn_result = fn()
        end.record()
        torch_npu.npu.synchronize()
        return fn_result, start.elapsed_time(end) / 1000.0

    # e2e time logger (train / infer / total + per-step/per-image averages).
    def log_e2e_time(timings, render_times, num_train_steps, num_val_images):
        if world_rank != 0 or not timings:
            return
        train_t = timings.get("train", 0.0)
        infer_t = timings.get("infer", 0.0)
        total_t = train_t + infer_t
        train_per_step_ms = train_t / num_train_steps * 1000.0 if num_train_steps > 0 else 0.0
        infer_render_t = render_times.get("infer", 0.0)
        infer_per_image_ms = infer_render_t / num_val_images * 1000.0 if num_val_images > 0 else 0.0
        print(
            f"[E2E] train={train_t:.3f}s infer={infer_t:.3f}s total={total_t:.3f}s "
            f"train_per_step={train_per_step_ms:.3f}ms infer_per_image={infer_per_image_ms:.3f}ms"
        )
        record = {
            "train_e2e_time_s": train_t,
            "infer_e2e_time_s": infer_t,
            "total_e2e_time_s": total_t,
            "train_per_step_ms": train_per_step_ms,
            "infer_per_image_ms": infer_per_image_ms,
        }
        try:
            with open(f"{cfg.result_dir}/e2e_time.json", "w") as f:
                json.dump(record, f, indent=2)
        except Exception as e:
            print(f"[E2E] failed to dump e2e timing: {e}")

    timings = {}           # total device-side time per phase (seconds)
    render_times = {}      # pure render wall-clock time per phase (seconds)
    # time_span 返回的被计时函数结果：eval 时为 (render_time, num_images)，
    # perf/train 模式为 None；先初始化为 None，避免部分分支未赋值。
    run_result = None
    # ===== [Profiling 修改] 结束 =====

    if cfg.ckpt is not None:
        step = _load_checkpoint_splats(cfg, runner)
        if cfg.perf_steps > 0:
            # perf mode: enable grad on splats, run forward+backward
            # iterations to trigger backward kernels for msprof collection.
            for key in runner.splats:
                runner.splats[key].requires_grad_(True)
            # ===== [Profiling 修改] 开始：包裹 perf_backward 计时 =====
            run_result, timings["train"] = time_span(
                lambda: runner.perf_backward(num_steps=cfg.perf_steps)
            )
            # ===== [Profiling 修改] 结束 =====
        elif cfg.perf_steps < 0:
            # forward-only perf mode: run N forward iterations (no backward)
            # ===== [Profiling 修改] 开始：包裹 perf_forward 计时 =====
            run_result, timings["train"] = time_span(
                lambda: runner.perf_forward(num_steps=-cfg.perf_steps)
            )
            # ===== [Profiling 修改] 结束 =====
        else:
            # run eval only (forward under no_grad)
            # ===== [Profiling 修改] 开始：包裹 eval 计时 =====
            run_result, timings["infer"] = time_span(lambda: runner.eval(step=step))
            render_times["infer"] = run_result[0] if run_result else 0.0
            # ===== [Profiling 修改] 结束 =====
    else:
        # ===== [Profiling 修改] 开始：包裹 train + eval 计时 =====
        run_result, timings["train"] = time_span(runner.train)
        # Standalone inference (eval) speed test after training.
        run_result, timings["infer"] = time_span(
            lambda: runner.eval(step=cfg.max_steps, stage="test")
        )
        render_times["infer"] = run_result[0] if run_result else 0.0
        # ===== [Profiling 修改] 结束 =====

    # ===== [Profiling 修改] 开始：汇总输出 e2e 时间 =====
    num_train_steps = cfg.max_steps if cfg.ckpt is None else abs(cfg.perf_steps)
    # eval 返回 (total_render_time, num_images)：优先使用实际评估张数
    # （mask 监督下无 mask 的图会被跳过）；perf 模式无 eval 时回退到验证集总张数。
    num_val_images = run_result[1] if (run_result and run_result[1] > 0) else len(runner.valset)
    log_e2e_time(timings, render_times, num_train_steps, num_val_images)
    # ===== [Profiling 修改] 结束 =====


def select_config_cls() -> type[Config]:
    use_fastgs = _use_fastgs()
    if "--fastgs" in sys.argv:
        sys.argv.remove("--fastgs")  # switch flag is not a tyro arg
    if use_fastgs:
        # Lazy import: keeps the fastgs_style package off the plain path.
        from fastgs_style.config import FastGSConfig
        return FastGSConfig
    if _use_cbs():
        # Lazy import: keeps cbs_style (and its A5-only checks) off the plain path.
        from cbs_style.config import CBSConfig
        return CBSConfig
    return Arch35Config if is_arch35() else Arch22Config


if __name__ == "__main__":
    """
    Usage:

    ```bash
    # Single NPU training (3dgs backend, A2/A3/A5)
    python -m train --data_dir data/360_v2/garden --result_dir results/garden
    ```

    ```bash
    # FastGS pipeline (fastgs_style/ package): --fastgs flag or FASTGS=1 env.
    # FASTGS=1 is the recommended form for multi-NPU (env survives spawn).
    python -m train --fastgs --data_dir data/360_v2/garden --result_dir results/garden_fastgs
    FASTGS=1 python -m train --data_dir data/360_v2/garden --result_dir results/garden_fastgs

    # CBS (cube-based splatting) backend, A5 only: cbs_style/ package
    # (--render-backend cbs selects CBSConfig + CBSRunner)
    python -m train --render-backend cbs --data_dir data/360_v2/garden --result_dir results/garden_cbs
    # optional: --lc-wsr-enable --use-weight-loss --if-depth-correct
    ```

    ```bash
    # Perf profiling (forward+backward)
    python -m train --ckpt checkpoints/ckpt_31_rank0_20w.pt --perf_steps 10 --render_backend 3dgs
    ```

    NOTE: E2E timing is always enabled and always printed after train/infer.
    """

    cfg = tyro.cli(select_config_cls())
    cfg.adjust_steps(cfg.steps_scaler)

    cli(main, cfg, verbose=True)
