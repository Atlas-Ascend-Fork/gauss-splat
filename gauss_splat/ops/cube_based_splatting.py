from typing_extensions import Literal

import torch, torch_npu
from torch.autograd import Function
from torch.nn import Module
from torch import Tensor
import torch.nn.functional as F

import gauss_splat.gsplat_c as _C
from .get_batch_render_schedule import get_batch_render_schedule_cpp
import acl
# import os
import numpy as np


class CubeBasedSplatting(Function):
    @staticmethod
    def forward(ctx,
                means2d: torch.Tensor,
                opacity: torch.Tensor,

                vi: torch.Tensor,
                conics: torch.Tensor,
                covars2d: torch.Tensor,
                cnt: torch.Tensor,
                tile_grid: torch.Tensor,
                colors: torch.Tensor,
                depths: torch.Tensor,
                bg_color: torch.Tensor,
                weight_background: torch.Tensor,
                image_width: int,
                image_height: int,
                tile_size=16,
                use_weight_loss=False,
                lb_sched: torch.Tensor=None,
                lb_sched_bwd: torch.Tensor=None,
                use_polynomial=False,
                use_tighter_culling=True,
                use_tightest_culling=False,
                gather_result: torch.Tensor=None,
                tiles_per_gauss: torch.Tensor=None,
                gather_valid_gauss: torch.Tensor=None,
                tiles_per_gauss_cumsum: torch.Tensor=None,
                tile_gs_num: torch.Tensor=None,
                tile_gs_start_pos: torch.Tensor=None,
                sort_offset: torch.Tensor=None,
                d_gs: torch.Tensor=None,
                alpha_max_out: torch.Tensor=None,
                grad_abs: torch.Tensor=None,
                use_approximate_bwd=None):

        if opacity is None:
            raise ValueError("Opacity must be Tensor while using FlashGS.")

        block_dim = acl.get_device_capability(0,1)[0]
        batch_size, camera_num, _, gauss_num = opacity.shape
        num_tile = tile_grid.shape[0]

        if gather_result is None:
            gather_result = torch.empty(
                batch_size, camera_num, 6, gauss_num,
                dtype=torch.float32,
                device=opacity.device
            )
        if tiles_per_gauss is None:
            tiles_per_gauss = torch.zeros(
                batch_size, camera_num, gauss_num,
                dtype=torch.float32,
                device=opacity.device
            )
        else:
            tiles_per_gauss.zero_()
        if gather_valid_gauss is None:
            gather_valid_gauss = torch.empty(
                batch_size, camera_num, int(block_dim),
                dtype=torch.int32,
                device=opacity.device
            )
        if tiles_per_gauss_cumsum is None:
            tiles_per_gauss_cumsum = torch.empty(
                batch_size, camera_num, gauss_num,
                dtype=torch.int32,
                device=opacity.device
            )
        if tile_gs_num is None:
            tile_gs_num = torch.zeros(
                batch_size, camera_num, num_tile,
                dtype=torch.int32,
                device=opacity.device
            )
        else:
            tile_gs_num.zero_()
        if tile_gs_start_pos is None:
            tile_gs_start_pos = torch.empty(
                batch_size, camera_num, num_tile,
                dtype=torch.int32,
                device=opacity.device
            )
        # if sort_offset is None:
        #     sort_offset = torch.empty(
        #         batch_size, camera_num,
        #         dtype=torch.int32,
        #         device=opacity.device
        #     )

        unsort_gather_gauss_idx, sort_gather_tilekey_depth, sort_indices = _C.cube_based_splatting_stage1(
            means2d,
            opacity,
            conics,
            covars2d,
            cnt,
            tile_grid,
            colors,
            depths,
            gather_result,
            tiles_per_gauss,
            gather_valid_gauss,
            tiles_per_gauss_cumsum,
            int(image_width),
            int(image_height),
            tile_size,
            int(block_dim),
            use_polynomial,
            use_tighter_culling,
            use_tightest_culling
        )

        # sort_gather_gauss_idx = torch.gather(unsort_gather_gauss_idx, dim=2, index=sort_indices)
        color_dim = colors.shape[2]

        # lb_sched = torch.zeros(batch_size, camera_num, block_dim * 3).int()

        # sta = 0
        # tile_per_core = num_tile // block_dim
        
        # for i in range(block_dim - 1):
        #     lb_sched[..., block_dim + i] = sta
        #     sta += tile_per_core
        #     lb_sched[..., block_dim*2 + i] = sta

        # lb_sched[..., block_dim + block_dim - 1] = sta 
        # lb_sched[..., block_dim*2 + block_dim - 1] = num_tile


        # lb_sched = get_batch_render_schedule_cpp(tile_gs_num, block_dim)

        # bg_color = torch.zeros(3, dtype=torch.float, device=means2d.device)

        sort_gather_gauss_idx, tile_gs_num, tile_gs_start_pos, unnorm_render_result, render_result, render_weight, render_alpha, gs_duplicated_features, gs_duplicated_rgbd = _C.cube_based_splatting_stage2(
            means2d,
            opacity,
            vi,
            conics,
            colors,
            depths,
            sort_gather_tilekey_depth,
            unsort_gather_gauss_idx,
            sort_indices,
            lb_sched,
            tile_grid,
            tile_gs_num,
            tile_gs_start_pos,
            bg_color,
            batch_size,
            camera_num,
            gauss_num,
            num_tile,
            tile_size,
            int(block_dim),
            weight_background.item()
        )
        render_channel_num = color_dim + 1
        # unnorm_render_result = unnorm_render_result.transpose(3, 4)
        unnorm_render_result = unnorm_render_result[..., :render_channel_num+1, :].contiguous() # b, c, num_tile, 16, cal_pixel
        unnorm_render_result = torch.nan_to_num(unnorm_render_result, nan=0.0, posinf=1e10, neginf=-1e10)
        if lb_sched is None:
            lb_sched = get_batch_render_schedule_cpp(tile_gs_num, block_dim)
        ctx.save_for_backward(
            unnorm_render_result,
            sort_gather_gauss_idx,
            sort_gather_tilekey_depth,
            gs_duplicated_features,
            gs_duplicated_rgbd,
            tile_gs_num,
            tile_gs_start_pos,
            bg_color
            # sort_offset
        )

        
        ctx.tile_size = tile_size
        ctx.lb_sched_bwd = lb_sched_bwd
        
        ctx.render_channel_num = render_channel_num # 4
        ctx.weight_background = weight_background.item()
        ctx.weight_background_shape = weight_background.shape

        # unnorm_render_result[..., :render_channel_num, :] /= unnorm_render_result[..., render_channel_num:render_channel_num+1, :] # b, c, num_tile, 4, cal_pixel /= b, c, num_tile, 4:5, cal_pixel
        # render_result = unnorm_render_result[..., :render_channel_num, :] # b, c, num_tile, 4, cal_pixel
        # weight = unnorm_render_result[..., render_channel_num:render_channel_num+1, :] + 0.1 # b, c, num_tile, 4:5, cal_pixel
        # render_result /= render_result = unnorm_render_result[..., :render_channel_num, :] 
        # raw_features = unnorm_render_result[..., :render_channel_num, :]
        # render_result = raw_features / weight
        ctx.use_weight_loss = use_weight_loss
        
        ctx.gauss_num = gauss_num
        ctx.d_gs = d_gs
        ctx.alpha_max_out = alpha_max_out
        ctx.grad_abs = grad_abs
        ctx.opacity = opacity               # saved for backward a-opacityxvi grad split
        ctx.vi = vi
        if use_approximate_bwd:
            ctx.accuracy_backward = 0
        else:
            ctx.accuracy_backward = 1

        return render_result, render_weight, render_alpha

    @staticmethod
    def backward(ctx, *v_args):
        v_color, v_weight = v_args[0], v_args[1]
        # v_alpha（dL/dalpha）：仅当 alpha 进入 loss 时非 None；None 时走零开销路径。
        v_alpha = v_args[2] if len(v_args) > 2 else None

        v_color = v_color.contiguous()

        tile_size = ctx.tile_size
        render_channel_num = ctx.render_channel_num
        
        unnorm_render_result, sort_gather_gauss_idx, sort_gather_tilekey_depth, \
        gs_duplicated_features, gs_duplicated_rgbd, \
        tile_gs_num, tile_gs_start_pos, bg_color = ctx.saved_tensors

        block_dim = acl.get_device_capability(0,1)[0]
        # print("block_dim", block_dim)
        if ctx.lb_sched_bwd is None:
            lb_sched = get_batch_render_schedule_cpp(tile_gs_num, block_dim // 2)
        else:
            lb_sched = ctx.lb_sched_bwd
        v_color = torch.nan_to_num(v_color, nan=0.0, posinf=1e10, neginf=-1e10)
        # unnorm_render_result = unnorm_render_result.contiguous()
        d_gs = ctx.d_gs
        alpha_max_out = ctx.alpha_max_out
        grad_abs = ctx.grad_abs
        if d_gs is None:
            d_gs = torch.zeros(
                v_color.shape[0],
                v_color.shape[1],
                6 + render_channel_num,
                ctx.gauss_num,
                dtype=torch.float32,
                device=v_color.device
            )
        else:
            d_gs.zero_()

        alpha_max_out.zero_()
        grad_abs.zero_()
        b_shape = (v_color.shape[0], v_color.shape[1], 1, ctx.gauss_num)
        d_opacity = torch.zeros(b_shape, dtype=torch.float32, device=v_color.device)
        d_vi = torch.zeros(b_shape, dtype=torch.float32, device=v_color.device)
        weight_background = ctx.weight_background

        if v_alpha is not None:
            v_alpha = v_alpha.contiguous()
        # kernel splits dL/dalpha into dL/dopacity (=v_alpha·vi) and dL/dvi (=v_alpha·opacity)
        v_gs, d_opacity, d_vi, d_weight_background = _C.cube_based_splatting_bwd(
            v_color, unnorm_render_result, gs_duplicated_features,
            gs_duplicated_rgbd, tile_gs_num, tile_gs_start_pos, sort_gather_gauss_idx,
            sort_gather_tilekey_depth, lb_sched, v_weight, bg_color, ctx.opacity, ctx.vi,
            v_alpha, tile_size, render_channel_num, int(ctx.use_weight_loss), int(block_dim),
            ctx.gauss_num, weight_background, ctx.accuracy_backward,
            d_gs, d_opacity, d_vi, alpha_max_out, ctx.grad_abs,
        )
        # print(d_weight_background)
        v_gs = torch.nan_to_num(v_gs, nan=0.0, posinf=1e10, neginf=-1e10)

        v_alpha = v_gs[:, :, :1, :].contiguous()    # dL/d(alpha=opacity*vi)
        v_means     = v_gs[:, :, 1:3, :].contiguous()
        v_conic2d   = v_gs[:, :, 3:6, :].contiguous()
        v_colors    = v_gs[:, :, 6:6+render_channel_num-1, :].contiguous()
        v_depths    = v_gs[:, :, 6+render_channel_num-1:6+render_channel_num, :].contiguous()

        grads = [None] * 31
        grads[0] = v_means
        grads[1] = d_opacity    # dL/dopacity (from kernel: v_alpha·vi) (opacity, idx1)
        grads[2] = d_vi         # dL/dvi      (from kernel: v_alpha·opacity) (vi, idx2)
        grads[3] = v_conic2d    # conics
        grads[7] = v_colors     # colors
        grads[8] = v_depths     # depths
        grads[10] = d_weight_background.reshape(ctx.weight_background_shape) if ctx.needs_input_grad[10] else None # weight_background

        return tuple(grads)

cube_based_splatting = CubeBasedSplatting.apply