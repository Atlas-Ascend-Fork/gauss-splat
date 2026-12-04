import torch, torch_npu


import gauss_splat.gsplat_c as _C

def get_batch_render_schedule_cpp(nums, num_bins):
    return _C.get_batch_render_schedule(nums, num_bins)
