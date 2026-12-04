import torch, torch_npu

import gauss_splat.gsplat_c as _C

def get_row_render_schedule_cpp(nums, num_bins, tiles_per_row):
    return _C.get_row_render_schedule(nums, num_bins, tiles_per_row)