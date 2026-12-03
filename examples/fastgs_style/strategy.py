# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# FastGS ADC strategy: extends the upstream gsplat ADCStrategy with
#  - VCD growth gating (dupli/split filtered by multi-view high-error count)
#  - budgeted prune (Gumbel top-k over prune candidates, weighted by importance)
# The upstream examples/gsplat/strategy/adc.py is left untouched.

from dataclasses import dataclass
from typing import Tuple

import torch

from gsplat.strategy import ADCStrategy
from gsplat.strategy.ops import duplicate, remove, split


@dataclass
class FastGSADCStrategy(ADCStrategy):
    # FastGS budgeted prune: at each densify step remove only this fraction of the
    # prune candidates, sampled with weight 1/(1e-6 + 1 - imp_n), i.e. prefer
    # removing candidates with high multi-view error; 0.0 disables it.
    fastgs_prune_budget: float = 0.5

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step, info) -> Tuple[int, int]:
        count = state["count"]
        grads = state["grad2d"] / count.clamp_min(1)   # (1) average over visibility
        device = grads.device

        is_grad_high = grads > self.grow_grad2d
        # (2) 3D-scale-aware clone vs split
        _scale_dim = 0 if self._is_channel_first else -1
        is_small = (torch.exp(params["scales"]).max(dim=_scale_dim).values
                    <= self.grow_scale3d * state["scene_scale"])
        is_dupli = is_grad_high & is_small
        is_large = ~is_small
        is_split = is_grad_high & is_large
        # (3) screen-space split, off by default (refine_scale2d_stop_iter == 0).
        if step < self.refine_scale2d_stop_iter:
            is_split |= state["radii"] > self.grow_scale2d

        # FastGS VCD gating: keep grow candidates only where the multi-view
        # statistics confirm persistent high error (vcd_ok); no signal present
        # (arch22, gaussian_ids unavailable) -> no filtering
        vcd_ok = state.get("vcd_ok")
        if vcd_ok is not None and vcd_ok.numel() == is_dupli.numel():
            is_dupli = is_dupli & vcd_ok
            is_split = is_split & vcd_ok

        n_dupli = int(is_dupli.sum().item())
        if n_dupli > 0:
            duplicate(params=params, optimizers=optimizers, state=state,
                      mask=is_dupli, is_channel_first=self._is_channel_first)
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
    def _prune_gs(self, params, optimizers, state, step, info) -> int:
        # (4) remove lowest-opacity GSs
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa
        # (3) screen-space pruning, off by default (refine_scale2d_stop_iter == 0).
        if step < self.refine_scale2d_stop_iter:
            is_prune = is_prune | (state["radii"] > self.prune_scale2d)

        # FastGS budgeted prune: when the VCD signal is available, prune only
        # fastgs_prune_budget of the candidates per step, weighted toward
        # high-error ones (weight 1/(1e-6 + 1 - imp_n): candidates sitting in
        # high-error regions are removed first)
        imp_n = state.get("vcd_imp_n")
        if (self.fastgs_prune_budget > 0.0 and imp_n is not None and imp_n.numel() == is_prune.numel()):
            n_cand = int(is_prune.sum().item())
            remove_budget = min(int(self.fastgs_prune_budget * n_cand), n_cand)
            if remove_budget > 0:
                cand_idx = is_prune.nonzero(as_tuple=True)[0]
                w = 1.0 / (1e-6 + 1.0 - imp_n[cand_idx])
                # weighted sampling without replacement via Gumbel top-k, kept graph-capture friendly for NPU
                u = torch.rand_like(w).clamp_(1e-12, 1.0 - 1e-12)
                gumbel = -torch.log(-torch.log(u))
                keys = torch.log(w) + gumbel
                _, topi = torch.topk(keys, k=remove_budget)
                sel = torch.zeros_like(is_prune)
                sel[cand_idx[topi]] = True
                is_prune = sel

        n_prune = int(is_prune.sum().item())
        if n_prune > 0:
            remove(params=params, optimizers=optimizers, state=state,
                   mask=is_prune, is_channel_first=self._is_channel_first)
        return n_prune
