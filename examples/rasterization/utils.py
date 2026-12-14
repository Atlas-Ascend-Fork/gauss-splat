# coding=utf-8
# Adapted from
# https://github.com/nerfstudio-project/gsplat/blob/main/examples/utils.py
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

import math
from math import exp
from typing import Dict, Optional, Tuple
import random
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch import Tensor
import torch.nn.functional as F
from torch.autograd import Variable


from datasets.colmap import Parser
C0 = 0.28209479177387814
# CBS view-importance coefficients use a 4th-degree SH basis.
CBS_CAMERA_SH_DEGREE = 4


def knn(x: Tensor, K: int = 4) -> Tensor:
    x_np = x.cpu().numpy()
    model = NearestNeighbors(n_neighbors=K, metric="euclidean").fit(x_np)
    distances, _ = model.kneighbors(x_np)
    return torch.from_numpy(distances).to(x)


def rgb_to_sh(rgb: Tensor) -> Tensor:
    return (rgb - 0.5) / C0


def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SSIM:
    window_cache = None

    @staticmethod
    def gaussian(window_size, sigma):
        gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()

    @staticmethod
    def create_window(window_size, channel):
        _1D_window = SSIM.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
        return window

    @staticmethod
    def ssim(img1, img2, window_size=11, size_average=True):
        channel = img1.size(-3)
        if (
            SSIM.window_cache is not None
            and SSIM.window_cache.shape[0] == channel
            and SSIM.window_cache.shape[-1] == window_size
        ):
            window = SSIM.window_cache
        else:
            window = SSIM.create_window(window_size, channel)
            SSIM.window_cache = window
        window.to(img1.device)
        window = window.type_as(img1)
        return SSIM._ssim(img1, img2, window, window_size, channel, size_average)

    @staticmethod
    def _ssim(img1, img2, window, window_size, channel, size_average=True):
        padding = window_size // 2
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)


def create_splats_with_optimizers(
    parser: Parser,
    init_type: str = "sfm",
    init_num_pts: int = 100_000,
    init_extent: float = 3.0,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    sparse_grad: bool = False,
    batch_size: int = 1,
    device: str = "npu",
    world_rank: int = 0,
    world_size: int = 1,
    is_channel_first: bool = False,
    lc_wsr_enable: bool = False,
    learnable_background: bool = False,
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    if init_type == "sfm":
        points = torch.from_numpy(parser.points).float()
        rgbs = torch.from_numpy(parser.points_rgb / 255.0).float()
    elif init_type == "random":
        points = init_extent * scene_scale * (torch.rand((init_num_pts, 3)) * 2 - 1)
        rgbs = torch.rand((init_num_pts, 3))
    else:
        raise ValueError("Please specify a correct init_type: sfm or random")

    # Initialize the GS size to be the average dist of the 3 nearest neighbors
    dist2_avg = (knn(points, 4)[:, 1:] ** 2).mean(dim=-1)  # [N,]
    dist_avg = torch.sqrt(dist2_avg)
    scales = torch.log(dist_avg * init_scale).unsqueeze(-1).repeat(1, 3)  # [N, 3]

    # Distribute the GSs to different ranks (also works for single rank)
    points = points[world_rank::world_size]
    rgbs = rgbs[world_rank::world_size]
    scales = scales[world_rank::world_size]

    N = points.shape[0]
    quats = torch.rand((N, 4))  # [N, 4]
    opacities = torch.logit(torch.full((N,), init_opacity))  # [N,]

    params = [
        # name, value, lr
        ("means", torch.nn.Parameter(
            points.t().contiguous() if is_channel_first else points.contiguous()
        ), 1.6e-4 * scene_scale),
        ("scales", torch.nn.Parameter(scales.t().contiguous() if is_channel_first else scales.contiguous()), 5e-3),
        ("quats", torch.nn.Parameter(quats.t().contiguous() if is_channel_first else quats.contiguous()), 1e-3),
        ("opacities", torch.nn.Parameter(opacities), 1e-2),
    ]

    # color is SH coefficients.
    colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))  # [N, K, 3]
    colors[:, 0, :] = rgb_to_sh(rgbs)
    if is_channel_first:
        colors = colors.permute(1, 2, 0).contiguous()  # [N,K,3] -> [K,3,N]

    colors_param = torch.nn.Parameter(colors)

    def sh_grad_hook(grad):
        grad_scaled = grad.clone()
        if is_channel_first:
            grad_scaled[1:, :, :] /= 20.0  # [K,3,N]
        else:
            grad_scaled[:, 1:, :] /= 20.0  # [N,K,3]
        return grad_scaled

    colors_param.register_hook(sh_grad_hook)
    params.append(("sh", colors_param, 2.5e-3))

    # CBS options (ignored by the 3dgs pipeline).
    if learnable_background:
        weight_background = torch.nn.Parameter(torch.tensor([0.02], dtype=torch.float32))
        params.append(("weight_background", weight_background, 0.01))

    if lc_wsr_enable:
        # CBS view-importance (Vi) SH coefficients, split like the customer
        # pipeline (GaussianPhoto3D) into the degree-0 term `features_do` and
        # the higher orders `features_ro`; the higher orders get a 1/20 learning
        # rate instead of a gradient hook. DC term 0.1/C0 so the initial Vi
        # equals 0.1. Always N-first, whatever the splats layout.
        sigma = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        params.append(("sigma", sigma, 0.1 * scene_scale))
        K = (CBS_CAMERA_SH_DEGREE + 1) ** 2
        features = torch.zeros((N, K, 3)).float()
        features[:, 0, :] = 0.1 * torch.ones((N, 3), dtype=torch.float) / C0
        features_do = torch.nn.Parameter(features[:, :1, :].contiguous())   # [N, 1, 3]
        features_ro = torch.nn.Parameter(features[:, 1:, :].contiguous())   # [N, K-1, 3]
        params.append(("features_do", features_do, 5e-2))
        params.append(("features_ro", features_ro, 5e-2 / 20))

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)
    # Scale learning rate based on batch size, reference:
    # https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
    # Note that this would not make the training exactly equivalent, see
    # https://arxiv.org/pdf/2402.18824v1
    BS = batch_size * world_size
    optimizer_class = None
    if sparse_grad:
        optimizer_class = torch.optim.SparseAdam
    else:
        import gauss_splat.gsplat_c as _gsplat_c
        if getattr(_gsplat_c, "use_arch35", False):
            from gauss_splat import NpuFusedAdamMultiLrOptimizer
            optimizer_class = NpuFusedAdamMultiLrOptimizer
        else:
            optimizer_class = torch.optim.Adam
    optimizers = {
        name: optimizer_class(
            [{"params": splats[name], "lr": lr * math.sqrt(BS), "name": name}],
            eps=1e-15 / math.sqrt(BS),
            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),
        )
        for name, _, lr in params
        if name != "sigma"
    }
    if "sigma" in splats:
        # CBS trains sigma with a plain Adam optimizer, separate from the fused one.
        sigma_lr = next(lr for name, _, lr in params if name == "sigma")
        optimizers["sigma"] = torch.optim.Adam(
            [{"params": splats["sigma"], "lr": sigma_lr * math.sqrt(BS), "name": "sigma"}],
            eps=1e-15 / math.sqrt(BS),
            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),
        )
    return splats, optimizers


# Parameter groups by layout:
#   Channel-first [D,N]: means, quats, scales
#   SH channel-first [K,3,N]: sh
#   N-first [N,...]: opacities
_CF_PARAMS = frozenset({"means", "quats", "scales"})
_SH_PARAMS = frozenset({"sh"})


def to_n_first(splats: dict) -> dict:
    """Convert channel-first splats to N-first [N,D]/[N,K,3] for checkpoint saving."""
    out = {}
    for k, v in splats.items():
        if k in _CF_PARAMS:
            out[k] = v.t().contiguous()   # [D,N] -> [N,D]
        elif k in _SH_PARAMS:
            out[k] = v.permute(2, 0, 1).contiguous()  # [K,3,N] -> [N,K,3]
        else:
            out[k] = v
    return out


def to_channel_first(splats: dict) -> dict:
    """Convert N-first splats [N,D]/[N,K,3] to channel-first [D,N]/[K,3,N] for training."""
    out = {}
    for k, v in splats.items():
        if k in _CF_PARAMS:
            out[k] = v.t().contiguous()   # [N,D] -> [D,N]
        elif k in _SH_PARAMS:
            out[k] = v.permute(1, 2, 0).contiguous()  # [N,K,3] -> [K,3,N]
        else:
            out[k] = v
    return out
