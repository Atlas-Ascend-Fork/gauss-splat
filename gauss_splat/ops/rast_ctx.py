import torch
from typing import NamedTuple
from gauss_splat import gsplat_c as _C
from .get_batch_render_schedule import get_batch_render_schedule_cpp


# Features
class Features:
    def __init__(self):
        self.backend = '3dgs'
        self.if_depth_correct = False
        self.use_arch35 = getattr(_C, "use_arch35", False)
        self.proj_backward_culling = getattr(_C, "use_arch35", False)
        self.pose_refine = getattr(_C, "use_arch35", False)
        self.covars_fused = getattr(_C, "sf_covars_fused", False)
        try:
            from gauss_splat.gsplat_c import (color_exposure_fwd, color_exposure_bwd)
            self.color_exposure_enable = True
        except ImportError:
            self.color_exposure_enable = False

class OutputConfig(NamedTuple):
    alpha_max_enable: bool = False
    grad_abs_enable: bool = False
    camera_grad_enable: bool = False

class RastCtx:
    def __init__(self):
        # features
        self.features = Features()

        # alpha max and grad abs
        self.alpha_max = None
        self.grad_abs = None
        self.last_N = 0
        self.compact_count = 0
        
        # projection forward outputs
        self.proj_forward_outputs = dict(
            means2d = None,
            depths = None,
            conics = None,
            compensations = None,
            det = None,
            radius = None,
            covars2d = None
        )

        # filter outputs
        self.filter_outputs = dict(
            means_culling = None,
            colors_culling = None,
            means2d_culling = None,
            depths_culling = None,
            radius_culling = None,
            covars2d_culling = None,
            conics_culling = None,
            opacities_culling = None,
            quats_culling = None,
            scales_culling = None,
            vi_culling = None,
            compensations_culling = None,
            proj_filter = None,
            cnt_float = None,
            filter_float = None,
            dense_indices = None
        )

        # projection backward outputs
        self.proj_backward_outputs = dict(
            v_pw = None,
            v_quats = None,
            v_scales = None,
            v_r = None,
            v_colors = None,
            v_opacities = None,
            v_viewmats = None,
            v_ks = None,
            dL_dvi = None,
            dL_dsigma = None
        )

        # cube_based_splatting (CBS backend) workspaces, allocated lazily by
        # cbs_outputs_for(); the projection/filter buffers above are shared
        # with the 3dgs pipeline.
        self.cbs_outputs = dict(
            lb_sched = None,
            lb_sched_bwd = None,
            gather_result = None,
            tiles_per_gauss = None,
            gather_valid_gauss = None,
            tiles_per_gauss_cumsum = None,
            tile_gs_num = None,
            tile_gs_start_pos = None,
            d_gs = None
        )
        self._cbs_key = None

    def prealloc_optional_output(self, B, C, N, device, output_config: OutputConfig):
        if getattr(_C, "sf_render_method", "clip_gsids") == "clip_lastids":
            if output_config.alpha_max_enable and (self.alpha_max is None or self.last_N != N):
                self.alpha_max = torch.zeros((B, C, N), device=device, dtype=torch.float32)
            if output_config.grad_abs_enable and (self.grad_abs is None or self.last_N != N):
                self.grad_abs = torch.zeros((B, C, 2, N), device=device, dtype=torch.float32)

    def prealloc_if_need(self, B, C, N, device, output_config: OutputConfig = OutputConfig()):
        # Pre-allocate all filter/culling tensors used by the forward
        # (and required for the backward) of projection_three_dims_gaussian_fused.
        self.prealloc_optional_output(B, C, N, device, output_config)
        config = (B, C, N, device, self.features.proj_backward_culling,
                  self.alpha_max is not None or self.grad_abs is not None)
        if getattr(self, "_allocation_config", None) != config:
            for outputs in (self.proj_forward_outputs, self.filter_outputs,
                            self.proj_backward_outputs):
                outputs.update({key: None for key in outputs})
            self._allocation_config = config

        # projection forward outputs
        outputs = self.proj_forward_outputs
        if outputs["means2d"] is None or self.last_N != N:
            outputs["means2d"] = torch.empty((B, C, 2, N), device=device, dtype=torch.float32)

        if outputs["depths"] is None or self.last_N != N:
            outputs["depths"] = torch.empty((B, C, 1, N), device=device, dtype=torch.float32)

        if outputs["conics"] is None or self.last_N != N:
            outputs["conics"] = torch.empty((B, C, 3, N), device=device, dtype=torch.float32)

        if outputs["compensations"] is None or self.last_N != N:
            outputs["compensations"] = torch.empty((B, C, 1, N), device=device, dtype=torch.float32)

        if outputs["det"] is None or self.last_N != N:
            outputs["det"] = torch.empty((B, C, 1, N), device=device, dtype=torch.float32)

        if outputs["radius"] is None or self.last_N != N:
            outputs["radius"] = torch.empty((B, C, 2, N), device=device, dtype=torch.float32)

        if outputs["covars2d"] is None or self.last_N != N:
            outputs["covars2d"] = torch.empty((B, C, 3, N), device=device, dtype=torch.float32)

        # filter outputs
        outputs = self.filter_outputs
        if outputs["means_culling"] is None or self.last_N != N:
            outputs["means_culling"] = torch.empty((B, C, 3, N), device=device, dtype=torch.float32)

        if outputs["colors_culling"] is None or self.last_N != N:
            outputs["colors_culling"] = torch.empty((B, C, 3, N), device=device, dtype=torch.float32)

        if outputs["means2d_culling"] is None or self.last_N != N:
            outputs["means2d_culling"] = torch.empty((B, C, 2, N), device=device, dtype=torch.float32)

        if outputs["depths_culling"] is None or self.last_N != N:
            outputs["depths_culling"] = torch.empty((B, C, N), device=device, dtype=torch.float32)

        if outputs["radius_culling"] is None or self.last_N != N:
            outputs["radius_culling"] = torch.empty((B, C, 2, N), device=device, dtype=torch.float32)

        if outputs["covars2d_culling"] is None or self.last_N != N:
            outputs["covars2d_culling"] = torch.empty((B, C, 3, N), device=device, dtype=torch.float32)

        if outputs["conics_culling"] is None or self.last_N != N:
            outputs["conics_culling"] = torch.empty((B, C, 3, N), device=device, dtype=torch.float32)

        if outputs["opacities_culling"] is None or self.last_N != N:
            outputs["opacities_culling"] = torch.empty((B, C, N), device=device, dtype=torch.float32)

        if outputs["quats_culling"] is None or self.last_N != N:
            outputs["quats_culling"] = torch.empty((B, C, 4, N), device=device, dtype=torch.float32)

        if outputs["scales_culling"] is None or self.last_N != N:
            outputs["scales_culling"] = torch.empty((B, C, 3, N), device=device, dtype=torch.float32)
    
        if outputs["vi_culling"] is None or self.last_N != N:
            outputs["vi_culling"] = torch.empty((B, C, N), device=device, dtype=torch.float32)

        if outputs["compensations_culling"] is None or self.last_N != N:
            outputs["compensations_culling"] = torch.empty((B, C, N), device=device, dtype=torch.float32)

        if outputs["proj_filter"] is None or self.last_N != N:
            outputs["proj_filter"] = torch.empty((B, C, (N + 7) // 8), device=device, dtype=torch.uint8)

        if outputs["cnt_float"] is None or self.last_N != N:
            outputs["cnt_float"] = torch.zeros((B, C), device=device, dtype=torch.float32)

        if outputs["filter_float"] is None or self.last_N != N:
            outputs["filter_float"] = torch.zeros((B, C, N), device=device, dtype=torch.float32)

        if outputs["dense_indices"] is None or self.last_N != N:
            outputs["dense_indices"] = torch.empty((B, C, N), device=device, dtype=torch.int32)

        # backward gradient tensors
        outputs = self.proj_backward_outputs
        if outputs["v_pw"] is None or self.last_N != N:
            outputs["v_pw"] = torch.zeros((B, 3, N), device=device, dtype=torch.float32) \
                if self.features.use_arch35 else torch.zeros((B, N, 3), device=device, dtype=torch.float32)

        if outputs["v_quats"] is None or self.last_N != N:
            outputs["v_quats"] = torch.zeros((B, 4, N), device=device, dtype=torch.float32) \
                if self.features.use_arch35 else torch.zeros((B, N, 4), device=device, dtype=torch.float32)

        if outputs["v_scales"] is None or self.last_N != N:
            outputs["v_scales"] = torch.zeros((B, 3, N), device=device, dtype=torch.float32) \
                if self.features.use_arch35 else torch.zeros((B, N, 3), device=device, dtype=torch.float32)

        if outputs["v_r"] is None or self.last_N != N:
            outputs["v_r"] = torch.zeros((B, C, 3, 3), device=device, dtype=torch.float32)

        ### more 3 dimension need to save alpha max and grad abs
        v_color_dim = 6 if (self.alpha_max is not None or self.grad_abs is not None) else 3
        if outputs["v_colors"] is None or self.last_N != N:
            outputs["v_colors"] = torch.zeros((B, v_color_dim, N), device=device, dtype=torch.float32)

        if outputs["v_opacities"] is None or self.last_N != N:
            outputs["v_opacities"] = torch.zeros((B, N), device=device, dtype=torch.float32)

        if output_config.camera_grad_enable:
            if outputs["v_viewmats"] is None:
                outputs["v_viewmats"] = torch.zeros((B, C, 16), device=device, dtype=torch.float32)

            if outputs["v_ks"] is None:
                outputs["v_ks"] = torch.zeros((B, C, 9), device=device, dtype=torch.float32)

        if outputs["dL_dvi"] is None or self.last_N != N:
            outputs["dL_dvi"] = torch.zeros((B * C, N), device=device, dtype=torch.float32)

        if outputs["dL_dsigma"] is None or self.last_N != N:
            outputs["dL_dsigma"] = torch.zeros((B * C, N), device=device, dtype=torch.float32)

        self.last_N = N

    def outputs_for_proj_forward(self):
        return list(self.proj_forward_outputs.values())

    def outputs_for_proj_backward(self):
        return list(self.proj_backward_outputs.values())

    def outputs_for_filter(self):
        return list(self.filter_outputs.values())

    def cbs_outputs_for(self, B, C, N, num_tile, block_dim, device, color_dim=3):
        """Return the cube_based_splatting workspaces, (re)allocated when the
        geometry (B, C, N, num_tile, block_dim, color_dim) changes.

        Mirrors the CBS reference rasterizer: `lb_sched`/`lb_sched_bwd` are static
        uniform schedules (one bin per tile) computed once per geometry; the
        gather/d_gs buffers are per-call scratch zeroed inside the op. `d_gs` has
        `6 + color_dim + 1` channels (means2d 2 + conics 3 + alpha 1 + colors + depth).
        """
        key = (B, C, N, num_tile, block_dim, color_dim)
        if self._cbs_key != key:
            block_dim = int(block_dim)
            outputs = self.cbs_outputs
            outputs["gather_result"] = torch.empty((B, C, 6, N), dtype=torch.float32, device=device)
            outputs["tiles_per_gauss"] = torch.zeros((B, C, N), dtype=torch.float32, device=device)
            outputs["gather_valid_gauss"] = torch.empty((B, C, block_dim), dtype=torch.int32, device=device)
            outputs["tiles_per_gauss_cumsum"] = torch.empty((B, C, N), dtype=torch.int32, device=device)
            outputs["tile_gs_num"] = torch.zeros((B, C, num_tile), dtype=torch.int32, device=device)
            outputs["tile_gs_start_pos"] = torch.empty((B, C, num_tile), dtype=torch.int32, device=device)
            outputs["d_gs"] = torch.empty((B, C, 6 + color_dim + 1, N), dtype=torch.float32, device=device)
            tile_gs_num = torch.ones((B, C, num_tile), dtype=torch.int32, device=device)
            outputs["lb_sched"] = get_batch_render_schedule_cpp(tile_gs_num, block_dim)
            outputs["lb_sched_bwd"] = get_batch_render_schedule_cpp(tile_gs_num, block_dim // 2)
            self._cbs_key = key
        return self.cbs_outputs
