# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# CBS densification strategy (ported from the CBS reference pipeline): a
# top-k gradient-budget grow (clone small / split large) plus screen-space
# pruning, with CBS-specific handling of the Vi coefficients `features_do` /
# `features_ro` (split clones share the Vi) and the global parameters `sigma` /
# `weight_background` (never pruned or concatenated).
# The upstream examples/gsplat/strategy/adc.py stays untouched.

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

import gauss_splat.gsplat_c as _C

# Scene-global [1] parameters: not per-Gaussian, excluded from grow/prune.
_GLOBAL_PARAMS = frozenset({"sigma", "weight_background"})
# Per-Gaussian SH-like parameters whose high-order gradient hook must be
# re-registered whenever the Parameter is rebuilt by grow/prune. The CBS Vi
# coefficients (`features_do` / `features_ro`) need no hook: their high orders
# are scaled via a 1/20 learning rate instead (customer-pipeline convention).
_SH_LIKE_PARAMS = frozenset({"sh"})


def build_rotation(q):
    """Normalized quaternions [N,4] (wxyz) -> rotation matrices [N,3,3]."""
    norm = torch.sqrt(q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1]
                      + q[:, 2] * q[:, 2] + q[:, 3] * q[:, 3])
    q = q / norm[:, None]
    R = torch.zeros((q.size(0), 3, 3), device=q.device)
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def register_sh_hook(param, is_channel_first=False, start_idx=1, scale=20.0):
    """Scale the high-order SH gradient by 1/scale (same as splats creation)."""
    def grad_hook(grad):
        grad_scaled = grad.clone()
        if is_channel_first:
            grad_scaled[start_idx:, :, :] /= scale   # [K, 3, N]
        else:
            grad_scaled[:, start_idx:, :] /= scale   # [N, K, 3]
        return grad_scaled
    param.register_hook(grad_hook)
    return param


def _state_get(optimizer, param):
    """Identity-based state lookup (avoids Tensor.__eq__ bool ambiguity)."""
    for k in optimizer.state:
        if k is param:
            return optimizer.state[k]
    return None


def _state_del(optimizer, param):
    for k in list(optimizer.state.keys()):
        if k is param:
            del optimizer.state[k]
            return


@dataclass
class CBSADCStrategy:
    """CBS recipe: refine in [refine_start_iter, refine_stop_iter), grow by a
    per-step top-k gradient budget (10% of N, capped at `cap_max`), prune by
    tracked screen-space radius. Opacity reset is not used (`reset_value` only
    exists so `Config._apply_densify_to_strategy` can propagate it)."""

    prune_opa: float = 0.005
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.01
    grow_scale2d: float = 0.05
    prune_scale3d: float = 0.1
    prune_scale2d: float = 0.15
    refine_scale2d_stop_iter: int = 6_000
    refine_start_iter: int = 3_000
    refine_stop_iter: int = 5_000
    reset_every: int = 3000
    refine_every: int = 100
    pause_refine_after_reset: int = 0
    cap_max: int = 600_000
    reset_value: float = 0.5
    key_for_gradient: Literal["means2d"] = "means2d"

    # Layout groups, set via set_channel_first():
    #   channel-first [D,N]: means, quats, scales; [K,3,N]: sh
    #   N-first [N,...]: opacities, features_do / features_ro (always N-first)
    _CHANNEL_FIRST_PARAMS = frozenset()
    _SH_PARAMS = frozenset()

    def set_channel_first(self, is_channel_first: bool):
        if is_channel_first:
            self._CHANNEL_FIRST_PARAMS = frozenset({"means", "quats", "scales"})
            self._SH_PARAMS = frozenset({"sh"})
        else:
            self._CHANNEL_FIRST_PARAMS = frozenset()
            self._SH_PARAMS = frozenset()

    # ------------------------------------------------------------------
    # Strategy interface (called by rasterization.runner.Runner)
    # ------------------------------------------------------------------
    def step_pre_backward(self, params, optimizers, state, step, info):
        assert self.key_for_gradient in info, "means2d is required but missing."
        # Retain every step (like ADCStrategy): outside the refine window the grad
        # is unused, but `CBSRunner._strategy_info` must still see a non-None
        # grad — otherwise `Runner.train` falls through to the 3dgs generic
        # densify branch and crashes on the CBS means2d (grad None).
        info[self.key_for_gradient].retain_grad()

    def step_post_backward(self, params, optimizers, state, step, info):
        if not self.refine_start_iter < step < self.refine_stop_iter:
            return None
        # Track max radii in image space for pruning; accumulate the means2d
        # gradient norm over the visible (compacted) Gaussians.
        visibility_filter = info["gaussian_ids"]
        radii = info["radii"].max(dim=-1).values
        self.max_radii2D[visibility_filter] = torch.max(
            self.max_radii2D[visibility_filter], radii[visibility_filter])
        self.add_densification_stats(info["means2d"], visibility_filter)

        if step % self.refine_every == 0:
            n_current = self._get_n(params["means"], "means")
            num_gs_densified = int(max(1, min(n_current * 0.1, self.cap_max - n_current)))
            self.densify_and_prune(optimizers, params, num_gs_densified, 0.005, torch.exp)
        return None
    def initialize_state(self, percent_dense, scaling_inverse_activation, total_pts,
                         scene_scale, device="npu"):
        """Allocate the accumulators; the state lives on the strategy itself, so
        the runner's `strategy_state` stays None."""
        self.percent_dense = percent_dense
        self.scaling_inverse_activation = scaling_inverse_activation
        self.device = device
        self.xyz_gradient_accum = torch.zeros((total_pts, 1), device=self.device)
        self.denom = torch.zeros((total_pts, 1), device=self.device)
        self.max_radii2D = torch.zeros((total_pts,), device=self.device)
        self.scene_scale = scene_scale
        return None

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------
    def _select(self, tensor, name, mask):
        if name in self._CHANNEL_FIRST_PARAMS:
            return tensor[:, mask]
        if name in self._SH_PARAMS:
            return tensor[:, :, mask]
        return tensor[mask]

    def _cat_n(self, existing, extension, name):
        if name in self._CHANNEL_FIRST_PARAMS:
            return torch.cat((existing, extension), dim=1)
        if name in self._SH_PARAMS:
            return torch.cat((existing, extension), dim=2)
        return torch.cat((existing, extension), dim=0)

    def _get_n(self, tensor, name):
        if name in self._CHANNEL_FIRST_PARAMS:
            return tensor.shape[1]
        if name in self._SH_PARAMS:
            return tensor.shape[2]
        return tensor.shape[0]

    def _register_hooks(self, name, param):
        if name in _SH_LIKE_PARAMS:
            # only `sh` follows the channel-first groups; the CBS Vi
            # coefficients carry no hook (lr-scaled instead).
            register_sh_hook(param, is_channel_first=(name in self._SH_PARAMS))

    # ------------------------------------------------------------------
    # Optimizer / parameter surgery
    # ------------------------------------------------------------------
    def _prune_optimizer(self, optimizers, mask):
        """Keep the Gaussians selected by `mask` in every per-Gaussian parameter."""
        optimizable_tensors = {}
        for name, optimizer in optimizers.items():
            if name in _GLOBAL_PARAMS:
                continue
            for group in optimizer.param_groups:
                group_name = group.get("name", name)
                if group_name in _GLOBAL_PARAMS:
                    continue
                param = group["params"][0]
                stored_state = _state_get(optimizer, param)

                new_param_data = self._select(param, group_name, mask)
                if stored_state is not None:
                    stored_state["exp_avg"] = self._select(stored_state["exp_avg"], group_name, mask)
                    stored_state["exp_avg_sq"] = self._select(stored_state["exp_avg_sq"], group_name, mask)
                    _state_del(optimizer, param)
                    new_param = nn.Parameter(new_param_data.requires_grad_(True))
                    self._register_hooks(group_name, new_param)
                    optimizer.state[new_param] = stored_state
                    group["params"][0] = new_param
                else:
                    new_param = nn.Parameter(new_param_data.requires_grad_(True))
                    self._register_hooks(group_name, new_param)
                    group["params"][0] = new_param
                optimizable_tensors[group_name] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, optimizers, params_dict, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(optimizers, valid_points_mask)
        for name, tensor in optimizable_tensors.items():
            params_dict[name] = tensor
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, optimizers, tensors_dict):
        optimizable_tensors = {}
        for name, optimizer in optimizers.items():
            if name in _GLOBAL_PARAMS:
                continue
            for group in optimizer.param_groups:
                group_name = group.get("name", name)
                if group_name in _GLOBAL_PARAMS or group_name not in tensors_dict:
                    continue
                extension_tensor = tensors_dict[group_name]
                param = group["params"][0]
                stored_state = _state_get(optimizer, param)

                new_param = nn.Parameter(
                    self._cat_n(param, extension_tensor, group_name).requires_grad_(True))
                self._register_hooks(group_name, new_param)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat(
                        (stored_state["exp_avg"], torch.zeros_like(extension_tensor)),
                        dim=self._n_dim(group_name))
                    stored_state["exp_avg_sq"] = torch.cat(
                        (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                        dim=self._n_dim(group_name))
                    _state_del(optimizer, param)
                    optimizer.state[new_param] = stored_state
                group["params"][0] = new_param
                optimizable_tensors[group_name] = group["params"][0]
        return optimizable_tensors

    def _n_dim(self, name):
        if name in self._CHANNEL_FIRST_PARAMS:
            return 1
        if name in self._SH_PARAMS:
            return 2
        return 0

    def densification_postfix(self, optimizers, params_dict, new_tensors):
        optimizable_tensors = self.cat_tensors_to_optimizer(optimizers, new_tensors)
        for name, tensor in optimizable_tensors.items():
            params_dict[name] = tensor
        total_pts = self._get_n(params_dict["means"], "means")
        self.xyz_gradient_accum = torch.zeros((total_pts, 1), device=self.device)
        self.denom = torch.zeros((total_pts, 1), device=self.device)
        self.max_radii2D = torch.zeros((total_pts,), device=self.device)

    # ------------------------------------------------------------------
    # Grow / prune
    #
    # grow 双实现二选一：不用的实现整体注释掉，densify_and_prune 中的调用同步切换。
    #
    # 切换回 torch 实现：取消下方 compute_densify_split_torch 的注释，并在
    # densify_and_prune 中改用它。
    # ------------------------------------------------------------------
    # def compute_densify_split_torch(self, params_dict, clone_mask, split_mask,
    #                                 scaling_activation):
    #     """Torch 原生 grow（r4 及之前的行为）。
    #
    #     clone：属性原样复制；Vi 系数 do/ro 父子各减半（父高斯保留）。
    #     split：子高斯 scale=s/1.6、位置=mean+R@N(0,s)、opacity 不变；
    #            子高斯 do/ro 取父值减半（父高斯由调用方剪除）。
    #     输出顺序与融合版一致：clones | childA 块 | childB 块。
    #     """
    #     N = 2
    #     cf = bool(self._CHANNEL_FIRST_PARAMS)
    #     n_clone = int(clone_mask.sum().item())
    #     n_split = int(split_mask.sum().item())
    #     if n_clone == 0 and n_split == 0:
    #         return None
    #
    #     # ---- clone 部分（原 densify_and_clone）----
    #     clone_tensors = {}
    #     if n_clone > 0:
    #         clone_tensors = {
    #             "means": self._select(params_dict["means"], "means", clone_mask),
    #             "sh": self._select(params_dict["sh"], "sh", clone_mask),
    #             "opacities": params_dict["opacities"][clone_mask],
    #             "scales": self._select(params_dict["scales"], "scales", clone_mask),
    #             "quats": self._select(params_dict["quats"], "quats", clone_mask),
    #         }
    #         sel = clone_mask.unsqueeze(-1).unsqueeze(-1)
    #         for name in ("features_do", "features_ro"):
    #             if name in params_dict:
    #                 with torch.no_grad():
    #                     parent = params_dict[name]
    #                     parent.data = torch.where(sel, parent.data / 2, parent.data)
    #                 clone_tensors[name] = params_dict[name][clone_mask]
    #
    #     # ---- split 部分（原 densify_and_split，mask 改由外部传入）----
    #     split_tensors = {}
    #     if n_split > 0:
    #         scaling_vals = scaling_activation(params_dict["scales"])
    #         if cf:
    #             sel_scales = scaling_vals[:, split_mask]                 # [3, M]
    #             stds = sel_scales.repeat(1, N)                           # [3, N*M]
    #             samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
    #             sel_quats = params_dict["quats"][:, split_mask].t().contiguous()
    #             rots = build_rotation(sel_quats).repeat(N, 1, 1)
    #             new_xyz = torch.bmm(rots, samples.t().unsqueeze(-1)).squeeze(-1)
    #             sel_means = params_dict["means"][:, split_mask].t().contiguous()
    #             new_xyz = (new_xyz + sel_means.repeat(N, 1)).t().contiguous()
    #             new_scaling = self.scaling_inverse_activation(
    #                 sel_scales.repeat(1, N) / (0.8 * N))
    #             new_rotation = params_dict["quats"][:, split_mask].repeat(1, N)
    #             new_features = params_dict["sh"][:, :, split_mask].repeat(1, 1, N)
    #         else:
    #             sel_scales = scaling_vals[split_mask]                    # [M, 3]
    #             stds = sel_scales.repeat(N, 1)                           # [N*M, 3]
    #             samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
    #             sel_quats = params_dict["quats"][split_mask].contiguous()
    #             rots = build_rotation(sel_quats).repeat(N, 1, 1)
    #             new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
    #             sel_means = params_dict["means"][split_mask].contiguous()
    #             new_xyz = (new_xyz + sel_means.repeat(N, 1)).contiguous()
    #             new_scaling = self.scaling_inverse_activation(
    #                 sel_scales.repeat(N, 1) / (0.8 * N))
    #             new_rotation = params_dict["quats"][split_mask].repeat(N, 1)
    #             new_features = params_dict["sh"][split_mask].repeat(N, 1, 1)
    #         split_tensors = {
    #             "means": new_xyz, "sh": new_features,
    #             "opacities": params_dict["opacities"][split_mask].repeat(N),
    #             "scales": new_scaling, "quats": new_rotation,
    #         }
    #         for name in ("features_do", "features_ro"):
    #             if name in params_dict:
    #                 split_tensors[name] = (
    #                     params_dict[name][split_mask].repeat(N, 1, 1) / N)
    #
    #     # ---- 合并（clones 在前，与融合版输出顺序一致）----
    #     merged = dict(clone_tensors) if clone_tensors else None
    #     if split_tensors:
    #         if merged is None:
    #             merged = dict(split_tensors)
    #         else:
    #             for k, v in split_tensors.items():
    #                 merged[k] = self._cat_n(merged[k], v, k)
    #     print(f"[DENSIFY][torch grow] clones={n_clone} splits={n_split} "
    #           f"added={n_clone + 2 * n_split} layout={'cf' if cf else 'nf'}", flush=True)
    #     return merged

    def compute_densify_split_fused(self, params_dict, clone_mask, split_mask,
                                    scaling_activation):
        """Fused grow via the A5 `densify_split` kernel.

        Call convention follows the CBS reference pipeline
        (`compute_densify_long_axis_split`, cbs_MetaGaussianSplat): the kernel
        takes channel-first raw params + activated scales, bool masks as uint8
        views and standard-normal noise, and emits the appended Gaussians in
        the stable order `clones | first children | second children` (m =
        clones + 2*splits). N-first splats are converted in/out here.

        Normal (noise) split mode: long_axis=0, edc=0 — identical geometry to
        the previous torch path (child scale = scales/1.6, child mean =
        mean + R @ (noise * scales), opacity unchanged), so only the Vi
        convention changes: do/ro are copied as-is (reference behaviour)
        instead of the old parent-halving.
        """
        cf = bool(self._CHANNEL_FIRST_PARAMS)
        n = self._get_n(params_dict["means"], "means")
        clones = int(clone_mask.sum(dtype=torch.int32).item())
        splits = int(split_mask.sum(dtype=torch.int32).item())
        m = clones + 2 * splits
        if m == 0:
            return None

        # ---- kernel inputs (channel-first raw params) ----
        if cf:
            means = params_dict["means"].contiguous()          # [3, N]
            quats = params_dict["quats"].contiguous()          # [4, N]
            raw_scales = params_dict["scales"].contiguous()    # [3, N]
            dc = params_dict["sh"][:1].contiguous()            # [1, 3, N]
            sh = params_dict["sh"][1:].contiguous()            # [K-1, 3, N]
        else:
            means = params_dict["means"].t().contiguous()      # [N,3] -> [3,N]
            quats = params_dict["quats"].t().contiguous()      # [N,4] -> [4,N]
            raw_scales = params_dict["scales"].t().contiguous()
            dc = params_dict["sh"][:, :1, :].permute(1, 2, 0).contiguous()
            sh = params_dict["sh"][:, 1:, :].permute(1, 2, 0).contiguous()
        scales = scaling_activation(raw_scales)                # [3, N] activated
        raw_opacity = params_dict["opacities"].reshape(-1, 1)  # [N, 1]

        # Standard-normal noise for the normal split; the kernel multiplies by
        # the per-Gaussian scales internally. No split -> empty [3, 0].
        noise = (torch.randn(3, 2 * splits, dtype=torch.float32, device=means.device)
                 if splits > 0 else
                 torch.zeros(3, 0, dtype=torch.float32, device=means.device))

        # Vi coefficients: the kernel copies them as-is; the appended tensors
        # are rebuilt from parent copies below (same result, and keeps the
        # torch-side N-first [N, K, 3] layout with the untouched channels 1/2).
        # Empty [0, 1, N] inputs are the ABI-documented form (see
        # tests/ops/test_densify_split.py).
        empty_vi = raw_scales.new_zeros((0, 1, n))

        om, oq, os_, oo, odc, osh, _odo, _oro = _C.densify_split(
            means, quats, raw_scales, raw_opacity,
            scales, raw_opacity,
            dc, sh,
            empty_vi, empty_vi,
            clone_mask.view(torch.uint8).contiguous(),
            split_mask.view(torch.uint8).contiguous(),
            noise,
            clones, splits,
            0, 0,     # long_axis=0 (noise split), edc=0
        )

        # ---- back to the splats layout ----
        if cf:
            new_means, new_quats, new_scales = om, oq, os_
            new_sh = torch.cat((odc, osh), dim=0)              # [K, 3, M]
        else:
            new_means = om.t().contiguous()                    # [M, 3]
            new_quats = oq.t().contiguous()                    # [M, 4]
            new_scales = os_.t().contiguous()                  # [M, 3]
            new_sh = torch.cat((odc.permute(2, 0, 1),          # [M, 1, 3]
                                osh.permute(2, 0, 1)), dim=1)  # [M, K, 3]
        new_tensors = {
            "means": new_means, "quats": new_quats,
            "scales": new_scales, "opacities": oo.reshape(-1),
            "sh": new_sh,
        }
        # Vi coefficients copy as-is (kernel / reference convention), in the
        # kernel output order clones | first children | second children.
        for name in ("features_do", "features_ro"):
            if name in params_dict:
                sel = params_dict[name][split_mask]
                new_tensors[name] = torch.cat(
                    (params_dict[name][clone_mask], sel, sel), dim=0)

        print(f"[DENSIFY][fused densify_split] clones={clones} splits={splits} "
              f"added={m} layout={'cf' if cf else 'nf'}", flush=True)
        return new_tensors

    @torch.no_grad()
    def densify_and_prune(self, optimizers, params_dict, top_k, extent, scaling_activation):
        if top_k > 0:
            grads = self.xyz_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
            grad_norms = torch.norm(grads, dim=-1)
            if top_k >= grad_norms.shape[0]:
                threshold_grad = 0.0
            else:
                threshold_grad = torch.topk(grad_norms, top_k)[0][-1].item()

            # 排除零梯度高斯，减少参与计算的高斯球数量以增强性能。
            densify_mask = (grad_norms >= threshold_grad) & (grad_norms > 0)
            scales_act = scaling_activation(params_dict["scales"])
            cf = bool(self._CHANNEL_FIRST_PARAMS)
            scale_max = (torch.amax(scales_act, dim=0) if cf
                         else torch.amax(scales_act, dim=-1))
            clone_mask = densify_mask & (scale_max <= self.percent_dense * extent)
            split_mask = densify_mask & ~clone_mask

            new_tensors = self.compute_densify_split_fused(
                params_dict, clone_mask, split_mask, scaling_activation)
            # torch 实现切换（需同时取消上方 compute_densify_split_torch 注释）：
            # new_tensors = self.compute_densify_split_torch(
            #     params_dict, clone_mask, split_mask, scaling_activation)
            if new_tensors is not None:
                # Split parents are replaced by their two children; clone
                # parents stay (reference `densify_and_prune_merge` flow:
                # prune(remove_mask) then append(new_attribute_dict)).
                self.prune_points(optimizers, params_dict, split_mask)
                self.densification_postfix(optimizers, params_dict, new_tensors)
        self._prune_gs(optimizers, params_dict)
        torch.npu.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor[update_filter, :2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    @torch.no_grad()
    def _prune_gs(self, optimizers, params_dict) -> int:
        is_prune = self.max_radii2D > self.prune_scale2d
        n_prune = int(is_prune.sum().item())
        if n_prune > 0:
            self.prune_points(optimizers, params_dict, is_prune)
        return n_prune
