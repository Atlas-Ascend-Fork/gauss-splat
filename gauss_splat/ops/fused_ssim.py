# coding=utf-8
# This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
# License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the specific language governing permissions and limitations under the License.

"""Fused masked-mean SSIM (3DGS semantics) on Ascend 950 (arch35).

The NPU kernel ``aclnnFusedSsimForward`` computes the zero-padded separable Gaussian window moments,
the unclamped SSIM map ``s`` and returns

* ``score``     : scalar masked mean ``sum(M * s) / D_safe`` (``D = sum(M)``, ``D_safe = D>0 ? D : 1``;
                   without a mask ``D_safe = N = B*C*H*W``),
* ``v_mu1, v_mu2, v_s12, v_s11``: per-pixel derivative coefficient maps already including the
  ``M / D_safe`` normalization, reused directly by the backward kernel:

  - ``v_mu1 = (M/D_safe) * ds/dmu1``, where ``mu1 = G(x)`` (window mean of x),
  - ``v_mu2 = (M/D_safe) * ds/dmu2``, where ``mu2 = G(y)`` (window mean of y),
  - ``v_s12 = (M/D_safe) * ds/ds12``, where ``s12 = G(x * y)`` (cross-correlation),
  - ``v_s11 = (M/D_safe) * 2 * ds/ds11``, where ``s11 = G(x^2)``; it is the same as
    ``s22 = G(y^2)`` and the implementation carries the common factor 2, i.e.
    ``2 * ds/ds11 = 2 * ds/ds22``.

  Without a mask ``M = 1`` and ``D_safe = N = B*C*H*W``; the backward pass uses
  ``dx = G(v_mu1) + y * G(v_s12) + x * G(v_s11)`` and
  ``dy = G(v_mu2) + x * G(v_s12) + y * G(v_s11)``.

``FusedSSIM`` / ``fused_ssim`` wrap the kernel with autograd support; the backward pass calls
``aclnnFusedSsimBackward`` with the saved derivative maps and never recomputes the window moments.
"""

from functools import lru_cache
from math import exp, isfinite

import torch
from torch.autograd import Function

from gauss_splat import gsplat_c

# True on Ascend 950 (arch35).  False on Atlas A2/A3 (arch22): the same bindings map to the
# arch22 operators (ssim_map + 5 window moments) and the public API returns the plain mean
# (no mask support on arch22).
_USE_ARCH35 = bool(getattr(gsplat_c, "use_arch35", False))

# the fused_ssim_forward kernel takes the 1D window zero-padded to this length
_WEIGHT_PAD_LEN = 16
_MAX_WINDOW_SIZE = 15


def _gaussian_1d(window_size: int, sigma: float) -> torch.Tensor:
    g = torch.tensor([exp(-(x - window_size // 2) ** 2 / (2.0 * sigma * sigma))
                       for x in range(window_size)], dtype=torch.float32)
    return g / g.sum()


def make_ssim_weight(window_size: int, sigma: float, device, dtype=torch.float32) -> torch.Tensor:
    """1D Gaussian window (sum == 1), zero-padded to length 16 (the kernel's fixed contract).

    ``window_size`` must be an odd integer in ``[1, 15]``.

    This public entry point always builds a fresh tensor, so callers own the result and may modify it
    in place. Internal callers that only read the window go through :func:`_cached_ssim_weight`.
    """
    if (not isinstance(window_size, int) or isinstance(window_size, bool)
            or window_size < 1 or window_size > _MAX_WINDOW_SIZE or window_size % 2 == 0):
        raise ValueError("window_size must be an odd number in [1, 15]")
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    w = torch.zeros(_WEIGHT_PAD_LEN, dtype=torch.float32)
    w[:window_size] = _gaussian_1d(window_size, sigma)
    return w.to(device=device, dtype=dtype)


@lru_cache(maxsize=32)
def _cached_ssim_weight(window_size: int, sigma: float, device: str, dtype: torch.dtype) -> torch.Tensor:
    """Module-level cache of the 1D Gaussian window (keyed by window_size, sigma, device, dtype).

    ``device`` is part of the key as ``str(device)`` so devices are hashable and stable. The returned
    tensor is **shared and read-only** (the kernel / binding only read it; ``FusedSSIM.forward`` saves
    it for backward). Callers must never modify it in place — use :func:`make_ssim_weight` for a
    private copy.
    """
    return make_ssim_weight(window_size, sigma, torch.device(device), dtype)


def _check_images(img1: torch.Tensor, img2: torch.Tensor) -> None:
    if img1.dtype != torch.float32 or img2.dtype != torch.float32:
        raise ValueError("fused_ssim requires float32 images")
    if img1.dim() not in (3, 4) or img2.dim() != img1.dim():
        raise ValueError("fused_ssim requires 3-D [C,H,W] or 4-D [B,C,H,W] images")
    if img1.shape != img2.shape:
        raise ValueError("img1 and img2 must have the same shape")
    if img1.device != img2.device:
        raise ValueError("img1 and img2 must be on the same device")


def _check_mask(mask: torch.Tensor, img1: torch.Tensor) -> None:
    if not _USE_ARCH35:
        raise ValueError("fused_ssim mask is not supported on arch22 (Atlas A2/A3); "
                         "pass mask=None or run on Ascend 950 (arch35)")
    if mask.requires_grad:
        raise ValueError("mask gradients are not supported (mask is fixed metadata)")
    if mask.dtype != torch.float32:
        raise ValueError("mask must be float32")
    if mask.device != img1.device:
        raise ValueError("mask must be on the same device as the images")
    b, _, h, w = img1.shape
    if not (mask.shape == (h, w) or mask.shape == (b, h, w) or mask.shape == (b, 1, h, w)):
        raise ValueError("mask must have shape [H,W], [B,H,W] or [B,1,H,W] matching the images")


def _normalize_images(img1: torch.Tensor, img2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if img1.dim() == 3:                      # [C,H,W] -> [B,C,H,W]
        return img1.unsqueeze(0), img2.unsqueeze(0)
    return img1, img2


def _normalize_mask(mask: torch.Tensor, img1: torch.Tensor) -> torch.Tensor:
    b = img1.shape[0]
    if mask.dim() == 2:                      # [H,W] -> [B,1,H,W]（广播到各批次）
        return mask.unsqueeze(0).unsqueeze(0).expand(b, 1, *mask.shape)
    if mask.dim() == 3:                      # [B,H,W] -> [B,1,H,W]
        return mask.unsqueeze(1)
    return mask


class FusedSSIM(Function):
    """Fused masked-mean SSIM returning a 0-dim scalar with analytic image gradients.

    ``FusedSSIM.apply(img1, img2, weight, window_size, mask)`` -> 0-dim ``score``.
    ``mask`` is ``None`` or a float32 weight tensor of shape ``[B,1,H,W]``
    (arch35 only). On arch35 the saved derivative maps ``v_mu1/v_mu2/v_s12/v_s11`` already include
    the ``M / D_safe`` normalization, so the backward pass scales them directly by ``grad_score``.
    ``weight`` is only read (and saved for backward), so a shared cached window from
    :func:`_cached_ssim_weight` is safe; callers must not modify it in place.
    """

    @staticmethod
    def forward(ctx, img1, img2, weight, window_size, mask):
        out = gsplat_c.fused_ssim_forward(img1, img2, weight, mask, window_size)
        ctx.window_size = window_size
        if _USE_ARCH35:
            # (score, v_mu1, v_mu2, v_s12, v_s11): the four derivative maps (already normalized
            # by M / D_safe) are saved for backward.
            score, v_mu1, v_mu2, v_s12, v_s11 = out
            ctx.save_for_backward(img1, img2, weight, v_mu1, v_mu2, v_s12, v_s11)
            return score.reshape(())
        # arch22: (ssim_map, mu1, mu2, S11, S22, S12); score is the plain mean of ssim_map.
        ssim_map, mu1, mu2, s11, s22, s12 = out
        ctx.save_for_backward(img1, img2, weight, mu1, mu2, s11, s22, s12)
        return ssim_map.mean().reshape(())

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors
        if _USE_ARCH35:
            img1, img2, weight, v_mu1, v_mu2, v_s12, v_s11 = saved
            # grad_out is the 0-dim upstream gradient of score; the binding reshapes it to [1] for aclnn.
            # The 1/D_safe factor is already folded into v_mu1/v_mu2/v_s12/v_s11, so backward scales
            # directly by grad_score.
            dx, dy = gsplat_c.fused_ssim_backward(grad_out.contiguous(), img1, img2, weight,
                                                  v_mu1, v_mu2, v_s12, v_s11, None, ctx.window_size)
            return ((dx if ctx.needs_input_grad[0] else None), (dy if ctx.needs_input_grad[1] else None),
                    None, None, None)
        img1, img2, weight, mu1, mu2, s11, s22, s12 = saved
        # arch22: scatter grad_score / N as the per-pixel grad_ssim_map of the arch22 backward.
        grad_map = torch.ones_like(img1).mul_(grad_out.reshape(()) / img1.numel())
        dx, dy = gsplat_c.fused_ssim_backward(grad_map, img1, img2, weight,
                                              mu1, mu2, s12, s11, s22, ctx.window_size)
        return ((dx if ctx.needs_input_grad[0] else None), (dy if ctx.needs_input_grad[1] else None),
                None, None, None)


def fused_ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 7,
               sigma: float = 0.75, mask: torch.Tensor = None) -> torch.Tensor:
    """Masked-mean SSIM (3DGS semantics: unclamped variance, C1 = 1e-4, C2 = 9e-4).

    img1 / img2: ``[B,C,H,W]`` or ``[C,H,W]`` float32 (``[C,H,W]`` is normalized to ``[B,C,H,W]``
    with ``unsqueeze(0)``). ``mask``: optional float32 weight of shape ``[H,W]``,
    ``[B,H,W]`` or ``[B,1,H,W]`` (normalized here to ``[B,1,H,W]``; ``[H,W]`` is broadcast over
    batches and the result is broadcast over channels); ``None`` means an all-ones mask
    (``mask`` requires arch35). Returns a 0-dim
    scalar ``score = sum(M * s) / D_safe`` where ``M`` is the mask weight, ``D = sum(M)``,
    ``D_safe = D > 0 ? D : 1`` (without mask ``M = 1`` and ``D_safe = N = B*C*H*W``).

    Architecture: on Ascend 950 (arch35) the masked mean and derivative maps are computed inside the
    fused kernels; on Atlas A2/A3 (arch22) the arch22 operators are used and ``mask`` is not
    supported (passing ``mask`` raises ``ValueError``).
    """
    _check_images(img1, img2)
    img1, img2 = _normalize_images(img1, img2)
    if mask is not None:
        _check_mask(mask, img1)
        mask = _normalize_mask(mask, img1)
    # Cached read-only window (module-level lru_cache): avoids the Python Gaussian loop + H2D copy
    # on every call; see _cached_ssim_weight for the read-only contract.
    weight = _cached_ssim_weight(window_size, sigma, str(img1.device), img1.dtype)
    score = FusedSSIM.apply(img1.contiguous(), img2.contiguous(), weight, window_size, mask)
    return score
