# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
import gauss_splat.gsplat_c as _C
from .rast_ctx import RastCtx


def _validate_bg_color(bg_color):
    """校验可选背景色输入；None 表示关闭。"""
    if bg_color is None:
        return
    if not torch.is_tensor(bg_color):
        raise ValueError("bg_color must be a torch.Tensor")
    if bg_color.dtype != torch.float32:
        raise ValueError(f"bg_color must be float32, got {bg_color.dtype}")
    if bg_color.dim() != 1 or bg_color.numel() != 3:
        raise ValueError(f"bg_color must have shape [3], got {tuple(bg_color.shape)}")


class CalcRender(torch.autograd.Function):
    """Render using the backend selected when the extension was built.

    clip_lastids (A5) returns an additional per-pixel ``alpha``; clip_gsids
    (A2/A3) has no alpha output and returns ``alpha=None``.
    """

    @staticmethod
    def forward(ctx, means, conic0s, conic1s, conic2s, opacities, colors,
                depths, tile_coords, offsets, sorted_gs_ids, bg_color=None, rast_ctx=None):
        rast_ctx = RastCtx() if rast_ctx is None else rast_ctx
        ctx.has_depth = depths is not None
        ctx.render_method = getattr(_C, "sf_render_method", "clip_gsids")
        if ctx.render_method not in ("clip_lastids", "clip_gsids"):
            raise RuntimeError(f"Unknown render method: {ctx.render_method}")
        _validate_bg_color(bg_color)
        if bg_color is not None:
            bg_color = bg_color.contiguous()
        sorted_gs_ids = sorted_gs_ids.to(torch.int64)
        gs = torch.cat([
            means, conic0s.unsqueeze(0), conic1s.unsqueeze(0),
            conic2s.unsqueeze(0), opacities.unsqueeze(0), colors,
            depths if ctx.has_depth else colors[0:1],
        ], dim=0).T.contiguous()

        ctx.has_bg = bg_color is not None
        alpha = None
        if ctx.render_method == "clip_lastids":
            color, depth, last_cumsum, error, last_ids, alpha = _C.calc_render_fwd_clip_last_ids(
                gs, tile_coords, offsets, sorted_gs_ids, bg_color)
            alpha_max = rast_ctx.alpha_max
            grad_abs = rast_ctx.grad_abs
            saved = (gs, tile_coords, offsets, sorted_gs_ids, last_cumsum, error, last_ids, alpha_max, grad_abs)
            if ctx.has_bg:
                ctx.save_for_backward(*saved, bg_color)
            else:
                ctx.save_for_backward(*saved)
        else:
            if bg_color is not None:
                raise ValueError("bg_color is only supported by the A5 clip_lastids render backend")
            color, depth, last_cumsum, error, gs_clip, alpha_clip = (
                _C.calc_render_fwd_double_clip_gsids(gs, tile_coords, offsets, sorted_gs_ids))
            ctx.save_for_backward(gs, tile_coords, offsets, sorted_gs_ids,
                last_cumsum, error, gs_clip, alpha_clip)
            ctx.has_bg = False

        # 输出梯度按需物化：只监督 depth/alpha 时 v_color 可为 None。
        ctx.set_materialize_grads(False)
        return (color, depth if ctx.has_depth else None, alpha)

    @staticmethod
    def backward(ctx, *v_args):
        v_color = v_args[0] if len(v_args) > 0 else None
        v_depth = v_args[1] if len(v_args) > 1 else None
        v_alpha = v_args[2] if len(v_args) > 2 else None
        saved = ctx.saved_tensors
        gs = saved[0]
        tile_coords = saved[1]
        t, p = tile_coords.size(0), tile_coords.size(2)

        # v_color 允许缺失（仅 supervision depth/alpha）；缺失时取零张量。
        if v_color is None:
            v_color = torch.zeros((3, t, p), dtype=torch.float32, device=gs.device)
        else:
            v_color = v_color.contiguous()
        # backward 契约要求 vDepth 为 [1,T,P]。
        if ctx.has_depth and v_depth is not None:
            v_depth = (v_depth if v_depth.dim() == 3 else v_depth.unsqueeze(0)).contiguous()
        else:
            v_depth = torch.zeros((1, t, p), dtype=torch.float32, device=gs.device)

        v_bg = None
        if ctx.render_method == "clip_lastids":
            gs, tile_coords, offsets, sorted_gs_ids, last_cumsum, error, last_ids, alpha_max, grad_abs = saved[:9]
            bg_color = saved[9] if ctx.has_bg else None
            # v_alpha 缺失时原样传 None（走 useVAlpha=0 零开销路径）；存在时 reshape 成 [T,P]。
            if v_alpha is not None:
                v_alpha = v_alpha.reshape(t, p).contiguous()
            if alpha_max is not None:
                alpha_max.zero_()
                alpha_max = alpha_max.reshape(-1)
            if grad_abs is not None:
                grad_abs.zero_()
                grad_abs = grad_abs.reshape(2, -1)
            v_gs = _C.calc_render_bwd_clip_last_ids(v_color, v_depth, last_cumsum, error, gs,
                        tile_coords, offsets, sorted_gs_ids, last_ids, bg_color, v_alpha,
                        alpha_max, grad_abs)
            if bg_color is not None and ctx.needs_input_grad[10]:
                v_bg = (v_color * torch.exp(last_cumsum).unsqueeze(0)).sum(dim=(1, 2))
        else:
            gs, tile_coords, offsets, sorted_gs_ids, last_cumsum, error, gs_clip, alpha_clip = saved
            v_gs = _C.calc_render_bwd_var_clip_gsids(v_color, v_depth, last_cumsum, error, gs,
                        tile_coords, offsets, sorted_gs_ids, gs_clip, alpha_clip)

        # 返回值个数必须等于 forward 入参个数（12）。
        return (v_gs[:, :2].T, v_gs[:, 2], v_gs[:, 3], v_gs[:, 4],
                v_gs[:, 5], v_gs[:, 6:9].T,
                v_gs[:, 9:].T if ctx.has_depth else None,
                None, None, None, v_bg, None)


calc_render = CalcRender.apply
