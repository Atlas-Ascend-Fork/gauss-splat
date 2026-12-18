# coding=utf-8
# Adapted from
# https://github.com/nerfstudio-project/gsplat/blob/main/gsplat/strategy/default.py
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch
from typing_extensions import Literal

from .base import Strategy, density_stats
from .ops import duplicate, remove, reset_opa, split


@dataclass
class ADCStrategy(Strategy):
    """Robust Adaptive Density Control (original-3DGS-style), per a validated
    NPU recipe. Combines:
      1. visibility-aware gradient accumulation (accumulate only for visible GSs,
         average by visibility count)
      2. 3D-scale-aware clone/split (small -> clone, large -> split)
      3. screen-space pruning (track max screen-space radius, prune too-large GSs;
         `screen_prune` is ungated, screen-space SPLIT stays off by default)
      4. 3D-scale pruning of oversized GSs after the first opacity reset
      5. hard cap on number of GSs (cap_max, default 6,000,000)
      6. periodic opacity reset (also resets the optimizer state for opacities)

    Point (1) fixes the dominant NPU-specific bug: the rasterizer returns
    means2d/radii/grad COMPACTED (visible GSs packed in front, in original-index
    ascending order). Treating `where(radii>0)` as the gaussian id silently
    misattributes gradients. The A5 rasterizer supplies the original IDs; the
    packed `proj_filter` is used as a fallback. Points (2)-(6) are
    robustness/regularization on top, of which point (5) is load-bearing for
    outdoor/unbounded scenes: without a hard cap, fixing (1) alone lets the
    gaussian count overshoot the kernel's safe memory ceiling (~3.7M) and
    crash/degrade quality on large scenes, even though it is strictly the best
    option for naturally-bounded indoor scenes.

    Args:
        prune_opa (float): GSs with opacity below this value will be pruned. Default is 0.005.
        grow_grad2d (float): GSs with image plane gradient above this value will be
          split/duplicated. Default is 0.0002.
        grow_scale3d (float): GSs with 3d scale (normalized by scene_scale) below this
          value will be duplicated. Above will be split. Default is 0.01.
        grow_scale2d (float): GSs with 2d scale (normalized by image resolution) above
          this value will be split. Default is 0.05.
        prune_scale3d (float): GSs with 3d scale (normalized by scene_scale) above this
          value will be pruned after the first opacity reset. Default is 0.1.
        prune_scale2d (float): GSs with 2d scale (normalized by image resolution) above
          this value will be pruned. Default is 0.15.
        refine_scale2d_stop_iter (int): Stop refining GSs based on 2d scale after this
          iteration. Default is 0. Set to a positive value to enable this feature.
        refine_start_iter (int): Start refining GSs after this iteration. Default is 500.
        refine_stop_iter (int): Stop refining GSs after this iteration. Default is 20_000.
        reset_every (int): Reset opacities every this steps. Default is 3000.
        refine_every (int): Refine GSs every this steps. Default is 100.
        pause_refine_after_reset (int): Pause refining GSs until this number of steps after
          reset, Default is 0 (no pause at all) and one might want to set this number to the
          number of images in training set.
        cap_max (int): Hard cap on the number of GSs (0 = off); the excess is removed
          by lowest opacity. Default is 6_000_000.
        screen_prune (bool): Prune GSs whose tracked max screen-space radius exceeds
          `prune_scale2d`, ungated by `refine_scale2d_stop_iter` (screen-space SPLIT
          stays gated/off to avoid overgrowth). On NPU this also avoids degenerate
          gaussians that trigger kernel ERR99999 on outdoor scenes. Default is True.
        reset_opacity (bool): Toggle the periodic opacity reset. Default is True.
        reset_value (float): The "reset" is an UPPER CAP that prevents opacity from
          saturating (anti-saturation), NOT the gsplat force-low-to-0.005 reset
          (gsplat's value=0.01 clamps opacities DOWN to ~0.01 -> blackout -> NPU
          can't recover). This is the max allowed opacity. Default is 0.5.
        absgrad (bool): Use absolute gradients for GS splitting, following AbsGS
          (arXiv:2404.10484); requires calling :func:`rasterization` with
          `absgrad=True` and a higher `grow_grad2d`, e.g., 0.0008. Default is False.
        revised_opacity (bool): Whether to use the revised opacity heuristic from
          arXiv:2404.06109 (experimental) when splitting. Default is False.
        verbose (bool): Whether to print verbose information. Default is False.
        key_for_gradient (str): Which variable uses for densification strategy.
          3DGS uses "means2d" gradient and 2DGS uses a similar gradient which stores
          in variable "gradient_2dgs". Default is "means2d".

    Examples:

        >>> from gsplat import ADCStrategy, rasterization
        >>> params: Dict[str, torch.nn.Parameter] | torch.nn.ParameterDict = ...
        >>> optimizers: Dict[str, torch.optim.Optimizer] = ...
        >>> strategy = ADCStrategy()
        >>> strategy.check_sanity(params, optimizers)
        >>> strategy_state = strategy.initialize_state()
        >>> for step in range(1000):
        ...     render_image, render_alpha, info = rasterization(...)
        ...     strategy.step_pre_backward(params, optimizers, strategy_state, step, info)
        ...     loss = ...
        ...     loss.backward()
        ...     strategy.step_post_backward(params, optimizers, strategy_state, step, info)

    """

    prune_opa: float = 0.005
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.01
    grow_scale2d: float = 0.05
    prune_scale3d: float = 0.1
    prune_scale2d: float = 0.15
    # (3) Screen-space (2d-scale) refine window; 0 = off by default.
    refine_scale2d_stop_iter: int = 0
    refine_start_iter: int = 500
    refine_stop_iter: int = 20_000
    reset_every: int = 3000
    refine_every: int = 100
    pause_refine_after_reset: int = 0
    # (5) hard cap
    cap_max: int = 6_000_000
    # (3) screen-space pruning: track per-GS max screen radius and prune artifacts
    # (big-on-screen GSs). Decoupled from screen-space SPLIT (which stays off by
    # default) to avoid overgrowth. On NPU this also avoids degenerate gaussians
    # that trigger kernel ERR99999 on outdoor scenes.
    screen_prune: bool = False
    # (6) opacity reset toggle. NOTE the recipe's "reset" is an UPPER CAP that prevents
    # opacity from saturating (anti-saturation), NOT the gsplat force-low-to-0.005 reset.
    # gsplat's value=0.01 clamps opacities DOWN to ~0.01 -> blackout -> NPU can't recover.
    # Here reset_value is the max allowed opacity (high -> gentle anti-saturation cap).
    reset_opacity: bool = True
    reset_value: float = 0.5
    absgrad: bool = False
    revised_opacity: bool = False
    verbose: bool = False
    key_for_gradient: Literal["means2d", "gradient_2dgs"] = "means2d"

    _is_channel_first: bool = False

    def set_channel_first(self, is_channel_first: bool):
        self._is_channel_first = is_channel_first

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        state = {"grad2d": None, "count": None, "scene_scale": scene_scale,
                 "radii": None}  # (3) always track screen-space radii
        return state

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities"]:
            assert key in params, f"{key} is required in params but missing."

    def step_pre_backward(self, params, optimizers, state, step, info):
        for view_info in info.get("view_infos", [info]):
            assert self.key_for_gradient in view_info, "means2d is required but missing."
            tensor = view_info[self.key_for_gradient]
            if tensor.requires_grad:
                tensor.retain_grad()

    def step_post_backward(self, params, optimizers, state, step, info, packed: bool = False):
        before = self._get_n(params["means"])
        if step >= self.refine_stop_iter:
            return density_stats(before, before)

        self._update_state(params, state, info, packed=packed)

        n_dupli = n_split = n_prune = n_capped = 0
        refined = (
            step > self.refine_start_iter
            and self.refine_every > 0
            and step % self.refine_every == 0
            and (self.reset_every <= 0
                 or step % self.reset_every >= self.pause_refine_after_reset)
        )
        if refined:
            n_dupli, n_split = self._grow_gs(params, optimizers, state, step, info)
            n_prune = self._prune_gs(params, optimizers, state, step, info)
            # (5) hard cap: grow freely, then if N>cap_max remove the lowest-opacity excess
            n_cur = self._get_n(params["means"])
            if self.cap_max > 0 and n_cur > self.cap_max:
                n_capped = n_cur - self.cap_max
                opa = torch.sigmoid(params["opacities"].flatten())
                _, low_ids = torch.topk(opa, k=n_capped, largest=False)
                cap_mask = torch.zeros(n_cur, dtype=torch.bool, device=opa.device)
                cap_mask[low_ids] = True
                remove(params=params, optimizers=optimizers, state=state, mask=cap_mask, is_channel_first=self._is_channel_first)
            if self.verbose:
                print(f"Step {step}: +{n_dupli} dup +{n_split} split -{n_prune} prune "
                      f"-{n_capped} capped -> {self._get_n(params['means'])} GSs")
            state["grad2d"].zero_()
            state["count"].zero_()
            state["radii"].zero_()
            torch.npu.empty_cache()

        # (6) periodic opacity reset (reset_opa also zeros the opacity optimizer state)
        if self.reset_opacity and self.reset_every > 0 and step % self.reset_every == 0 and step > 0:
            # cap opacities at reset_value (prevents saturation; NOT a force-low reset)
            reset_opa(params=params, optimizers=optimizers, state=state,
                      value=self.reset_value)

        after = self._get_n(params["means"])
        return density_stats(
            before,
            after,
            dup=n_dupli,
            split=n_split,
            prune=n_prune,
            capped=n_capped,
            refined=refined,
        )

    def _get_n(self, t):
        if self._is_channel_first and t.dim() == 2 and t.shape[0] == 3:
            return t.shape[1]
        if self._is_channel_first and t.dim() == 3 and t.shape[1] == 3:
            return t.shape[-1]
        return t.shape[0]

    def _scale_max(self, scales):
        """Per-Gaussian max 3D scale along the value axis."""
        dim = 0 if self._is_channel_first else -1
        return torch.exp(scales).max(dim=dim).values

    def _update_state(self, params, state, info, packed: bool = False):
        if "view_infos" in info:
            # Accumulate every view before step_post_backward mutates the Gaussians.
            for view_info in info["view_infos"]:
                tensor = view_info[self.key_for_gradient]
                gradient = tensor.absgrad if self.absgrad else tensor.grad
                if gradient is None:
                    raise RuntimeError("Per-view means2d gradient is missing; call step_pre_backward before backward")
                proxy = torch.empty_like(gradient[0, 0].transpose(0, 1))
                if self.absgrad:
                    proxy.absgrad = gradient[0, 0].transpose(0, 1)
                else:
                    proxy.grad = gradient[0, 0].transpose(0, 1)
                per_view = dict(view_info)
                per_view[self.key_for_gradient] = proxy
                per_view["radii"] = view_info["radii"][0, 0].transpose(0, 1)
                per_view["proj_filter"] = view_info["proj_filter"][0, 0]
                # Undo the camera averaging in the training loss consistently.
                per_view["n_cameras"] = info["n_cameras"]
                self._update_state(params, state, per_view, packed=False)
            return

        for key in ["width", "height", "n_cameras", "radii", "gaussian_ids",
                    self.key_for_gradient]:
            assert key in info, f"{key} is required but missing."

        if self.absgrad:
            grads = info[self.key_for_gradient].absgrad.clone()
        else:
            grads = info[self.key_for_gradient].grad.clone()
        grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]

        n_gaussian = self._get_n(params["means"])
        device = grads.device
        if state["grad2d"] is None:
            state["grad2d"] = torch.zeros(n_gaussian, device=device)
        if state["count"] is None:
            state["count"] = torch.zeros(n_gaussian, device=device)
        if state["radii"] is None:
            state["radii"] = torch.zeros(n_gaussian, device=device)

        # (1) visibility-aware accumulation. CRITICAL: the NPU rasterizer returns
        # means2d/radii/grad COMPACTED (visible GSs packed in front, in original-index
        # ascending order). Using where(radii>0) as gaussian-ids is WRONG — those are
        # compacted positions, not original ids -> grads get attributed to the wrong GSs.
        # Map compacted gradients back to original IDs. A2/A3 may only provide
        # proj_filter, a little-endian bitfield (uint8) or a bool mask over the
        # original Gaussian count.
        gaussian_ids = info.get("gaussian_ids")
        pf = info.get("proj_filter", None)
        if gaussian_ids is not None and not packed:
            nvis = gaussian_ids.numel()
            sel = (info["radii"][:nvis] > 0.0).all(dim=-1)
            gs_ids = gaussian_ids.to(device=device, dtype=torch.long)[sel]
            grads = grads[:nvis][sel]
            radii = info["radii"][:nvis][sel].max(dim=-1).values
        elif pf is not None and not packed:
            import numpy as np
            n_gs = int(info.get("n_gaussians", state["grad2d"].numel()))
            if pf.dtype == torch.uint8:
                bits = np.unpackbits(pf.reshape(-1).cpu().numpy(), bitorder="little")[:n_gs].astype(bool)
            else:
                bits = pf.reshape(-1).cpu().numpy()[:n_gs] != 0
            vis = torch.from_numpy(bits).to(grads.device)
            gs_ids = vis.nonzero(as_tuple=True)[0]                      # true original ids
            sel = (info["radii"] > 0.0).all(dim=-1)                     # True in [0:nvis] (compacted)
            grads_sel = grads[sel]
            radii_sel = info["radii"][sel].max(dim=-1).values
            # proj_filter (projection-level) vs compacted (render-level) can differ by ~1;
            # truncate to the common prefix (order-preserving) to align 1:1.
            nvis = min(gs_ids.numel(), grads_sel.shape[0])
            gs_ids = gs_ids[:nvis]
            grads = grads_sel[:nvis]
            radii = radii_sel[:nvis]
        elif packed:
            gs_ids = info["gaussian_ids"]
            radii = info["radii"].max(dim=-1).values
        else:
            sel = (info["radii"] > 0.0).all(dim=-1)
            gs_ids = torch.where(sel)[1]
            grads = grads[sel]
            radii = info["radii"][sel].max(dim=-1).values
        state["grad2d"].index_add_(0, gs_ids, grads.norm(dim=-1))
        state["count"].index_add_(0, gs_ids,
                                  torch.ones_like(gs_ids, dtype=torch.float32))
        # (3) track max screen-space radius (normalized to [0,1])
        state["radii"].scatter_reduce_(
            0,
            gs_ids,
            radii.to(state["radii"].dtype) / float(max(info["width"], info["height"])),
            reduce="amax",
            include_self=True,
        )

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step, info) -> Tuple[int, int]:
        count = state["count"]
        grads = state["grad2d"] / count.clamp_min(1)   # (1) average over visibility
        device = grads.device

        is_grad_high = grads > self.grow_grad2d
        # (2) 3D-scale-aware clone vs split
        is_small = (self._scale_max(params["scales"])
                    <= self.grow_scale3d * state["scene_scale"])
        is_dupli = is_grad_high & is_small
        is_large = ~is_small
        is_split = is_grad_high & is_large
        # (3) screen-space split, off by default (refine_scale2d_stop_iter == 0).
        if step < self.refine_scale2d_stop_iter:
            is_split |= state["radii"] > self.grow_scale2d

        n_dupli = int(is_dupli.sum().item())
        if n_dupli > 0:
            duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli, is_channel_first=self._is_channel_first)
        # new dupli'd GSs are appended; they must not be split this round
        is_split = torch.cat(
            [is_split, torch.zeros(n_dupli, dtype=torch.bool, device=device)])
        n_split = int(is_split.sum().item())
        if n_split > 0:
            split(params=params, optimizers=optimizers, state=state,
                  mask=is_split, revised_opacity=self.revised_opacity,
                  is_channel_first=self._is_channel_first)
        return n_dupli, n_split

    @torch.no_grad()
    def _prune_mask(self, params, state, step) -> torch.Tensor:
        """Boolean mask of GSs selected for pruning (before any budgeting)."""
        # (4) remove lowest-opacity GSs
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa
        # (3) screen-space pruning (decoupled from screen-split, ungated): prune
        # artifacts / degenerate big-on-screen GSs.
        if (self.screen_prune or step < self.refine_scale2d_stop_iter) and state.get("radii") is not None:
            is_prune = is_prune | (state["radii"] > self.prune_scale2d)
        # (4) prune oversized GSs, but only after the first opacity reset
        if self.screen_prune and step > self.reset_every:
            is_too_big = (
                self._scale_max(params["scales"])
                > self.prune_scale3d * state["scene_scale"]
            )
            if step < self.refine_scale2d_stop_iter:
                is_too_big |= state["radii"] > self.prune_scale2d
            is_prune = is_prune | is_too_big
        return is_prune

    @torch.no_grad()
    def _prune_gs(self, params, optimizers, state, step, info) -> int:
        is_prune = self._prune_mask(params, state, step)
        n_prune = int(is_prune.sum().item())
        if n_prune > 0:
            remove(params=params, optimizers=optimizers, state=state, mask=is_prune, is_channel_first=self._is_channel_first)
        return n_prune
