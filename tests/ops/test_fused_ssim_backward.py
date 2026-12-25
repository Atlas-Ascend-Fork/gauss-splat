# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import math

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from gauss_splat import gsplat_c
from gauss_splat.ops.fused_ssim import fused_ssim

WEIGHT_LEN = 16
C1, C2 = 0.01 ** 2, 0.03 ** 2
ATOL_D = 3.0e-5
RTOL_D = 3.0e-4
ATOL_K1 = 1.0e-4
RTOL_K1 = 1.0e-3

pytestmark = pytest.mark.skipif(not bool(getattr(gsplat_c, "use_arch35", False)), reason="arch35/A5 only")


def _make_weight(window_size, sigma=0.75, device="npu"):
    g = torch.tensor([math.exp(-((i - window_size // 2) ** 2) / (2.0 * sigma ** 2))
                      for i in range(window_size)], dtype=torch.float32)
    w = torch.zeros(WEIGHT_LEN, dtype=torch.float32)
    w[:window_size] = g / g.sum()
    return w.to(device)


def _sep_filter(x, weight, window_size):
    return _conv(x, weight, window_size, transpose=True)


def _conv(x, weight, window_size, transpose=False):
    k = int(window_size)
    w2d = torch.outer(weight[:k], weight[:k]).reshape(1, 1, k, k)
    t = x.reshape(-1, 1, x.shape[-2], x.shape[-1])
    fn = F.conv_transpose2d if transpose else F.conv2d
    return fn(t, w2d, padding=k // 2).reshape_as(x)


def _ref_maps(x, y, weight, window_size, mask=None):
    u, v = _conv(x, weight, window_size), _conv(y, weight, window_size)
    xx, yy, xy = _conv(x * x, weight, window_size), _conv(y * y, weight, window_size), \
        _conv(x * y, weight, window_size)
    a_ = 2 * u * v + C1
    b_ = 2 * (xy - u * v) + C2
    p_ = u * u + v * v + C1
    q_ = (xx - u * u) + (yy - v * v) + C2
    s = a_ * b_ / (p_ * q_)
    h = 2.0 / (p_ * q_)
    # v_mu1 = s 对 mu1=G(x) 的导数系数；v_mu2 = s 对 mu2=G(y) 的导数系数；
    # v_s12 = s 对 s12=G(x*y) 的导数系数；v_s11 = s 对 s11=G(x^2) 的导数系数
    # （与 s22=G(y^2) 相同，实现含公共因子 2，即 2*ds/ds11 = 2*ds/ds22）
    v_mu1 = h * (v * (b_ - a_) - s * u * (q_ - p_))
    v_mu2 = h * (u * (b_ - a_) - s * v * (q_ - p_))
    v_s12 = h * a_
    v_s11 = -h * s * p_
    if mask is not None:
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0).expand(x.shape[0], 1, *mask.shape)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(1)
    m = torch.ones_like(s) if mask is None else torch.broadcast_to(mask.float(), x.shape)
    d = m.sum()
    inv_d = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
    return m * v_mu1 * inv_d, m * v_mu2 * inv_d, m * v_s12 * inv_d, m * v_s11 * inv_d


def _mask(kind, shape, gen):
    b, c, h, w = shape
    if kind is None:
        return None
    if kind == "HW":
        return torch.rand(h, w, generator=gen)
    if kind == "BHW":
        return torch.rand(b, h, w, generator=gen)
    if kind == "B1HW":
        return torch.rand(b, 1, h, w, generator=gen)
    raise ValueError(kind)


def _mask_b1hw(mask, b):
    if mask.dim() == 2:
        return mask.unsqueeze(0).unsqueeze(0).expand(b, 1, *mask.shape)
    if mask.dim() == 3:
        return mask.unsqueeze(1)
    return mask


def _ref_backward(grad, x, y, v_mu1, v_mu2, v_s12, v_s11, weight, window_size):
    x, y, v_mu1, v_mu2, v_s12, v_s11 = (
        t.detach().cpu().to(torch.float64) for t in (x, y, v_mu1, v_mu2, v_s12, v_s11))
    w = weight.detach().cpu().to(torch.float64)
    g_vmu1, g_vmu2 = _sep_filter(v_mu1, w, window_size), _sep_filter(v_mu2, w, window_size)
    g_vs12, g_vs11 = _sep_filter(v_s12, w, window_size), _sep_filter(v_s11, w, window_size)
    # dx = G(v_mu1) + y*G(v_s12) + x*G(v_s11)；dy = G(v_mu2) + x*G(v_s12) + y*G(v_s11)
    dx = (g_vmu1 + y * g_vs12 + x * g_vs11) * float(grad)
    dy = (g_vmu2 + x * g_vs12 + y * g_vs11) * float(grad)
    return dx, dy


def _assert_close(name, actual, golden, d, window_size):
    actual = actual.detach().cpu().to(torch.float64)
    if window_size == 1:
        assert torch.allclose(actual, golden, atol=ATOL_K1, rtol=RTOL_K1), \
            f"{name}: max|diff|={float((actual - golden).abs().max()):.3e}"
        return
    err = (d * actual - d * golden).abs()
    tol = ATOL_D + RTOL_D * (d * golden).abs()
    assert int((err > tol).sum()) == 0, \
        f"{name}: max|D*diff|={float(err.max()):.3e}"


def test_backward_matches_reference():
    cases = [((1, 3, 16, 16), 7), ((1, 3, 64, 70), 11), ((2, 1, 32, 33), 15),
             ((1, 2, 1, 1), 15), ((1, 2, 5, 7), 1),
             ((1, 2, 17, 300), 11), ((1, 2, 17, 257), 7)]
    for shape, window_size in cases:
        torch.manual_seed(2026)
        x = torch.rand(shape).npu()
        y = torch.rand(shape).npu()
        weight = _make_weight(window_size)
        _, v_mu1, v_mu2, v_s12, v_s11 = gsplat_c.fused_ssim_forward(x, y, weight, None, window_size)
        grad = torch.tensor([0.7], device=x.device)
        dx, dy = gsplat_c.fused_ssim_backward(
            grad, x, y, weight, v_mu1, v_mu2, v_s12, v_s11, None, window_size)
        ref_dx, ref_dy = _ref_backward(
            grad, x, y, v_mu1, v_mu2, v_s12, v_s11, weight, window_size)
        assert dx.shape == x.shape and dy.shape == x.shape
        d = float(x.numel())
        _assert_close("dx", dx, ref_dx, d, window_size)
        _assert_close("dy", dy, ref_dy, d, window_size)


def test_backward_grad_zero_is_zero():
    torch.manual_seed(11)
    x = torch.rand(1, 2, 6, 7).npu()
    y = torch.rand(1, 2, 6, 7).npu()
    weight = _make_weight(7)
    _, v_mu1, v_mu2, v_s12, v_s11 = gsplat_c.fused_ssim_forward(x, y, weight, None, 7)
    grad = torch.zeros(1, device=x.device)
    dx, dy = gsplat_c.fused_ssim_backward(
        grad, x, y, weight, v_mu1, v_mu2, v_s12, v_s11, None, 7)
    assert torch.equal(dx, torch.zeros_like(dx)) and torch.equal(dy, torch.zeros_like(dy))


def test_backward_zero_mask_is_zero():
    torch.manual_seed(12)
    x = torch.rand(2, 3, 4, 5).npu()
    y = torch.rand(2, 3, 4, 5).npu()
    weight = _make_weight(9)
    mask = torch.zeros(2, 1, 4, 5, device=x.device)
    score, v_mu1, v_mu2, v_s12, v_s11 = gsplat_c.fused_ssim_forward(x, y, weight, mask, 9)
    assert float(score.item()) == 0.0
    for m in (v_mu1, v_mu2, v_s12, v_s11):
        assert torch.equal(m, torch.zeros_like(m))
    grad = torch.tensor([0.8], device=x.device)
    dx, dy = gsplat_c.fused_ssim_backward(
        grad, x, y, weight, v_mu1, v_mu2, v_s12, v_s11, None, 9)
    assert torch.equal(dx, torch.zeros_like(dx)) and torch.equal(dy, torch.zeros_like(dy))


def test_backward_x_equals_y():
    torch.manual_seed(13)
    x = torch.rand(1, 2, 8, 8).npu()
    weight = _make_weight(5)
    _, v_mu1, v_mu2, v_s12, v_s11 = gsplat_c.fused_ssim_forward(x, x.clone(), weight, None, 5)
    grad = torch.tensor([0.9], device=x.device)
    dx, dy = gsplat_c.fused_ssim_backward(
        grad, x, x.clone(), weight, v_mu1, v_mu2, v_s12, v_s11, None, 5)
    # x == y 时 v_mu1 = v_mu2 = 0、v_s11 = -v_s12 精确 → dx = dy = 0 精确（零 golden 零容差）
    assert torch.equal(dx, torch.zeros_like(dx)) and torch.equal(dy, torch.zeros_like(dy))


@pytest.mark.parametrize("shape,window_size,mask_kind", [
    ((1, 3, 16, 20), 7, None),
    ((1, 3, 32, 40), 11, "B1HW"),
    ((2, 1, 24, 25), 15, "BHW"),
    ((2, 3, 16, 20), 11, "HW"),
    ((1, 2, 17, 300), 11, "B1HW"),   # W > 256：多 x-tile / 右边界 tile 端到端对拍
])
def test_backward_end_to_end_matches_reference(shape, window_size, mask_kind):
    gen = torch.Generator().manual_seed(7)
    x = torch.rand(*shape, generator=gen)
    y = torch.rand(*shape, generator=gen)
    mask = _mask(mask_kind, shape, gen)
    sigma = 1.5 if window_size == 11 else 0.75
    weight_cpu = _make_weight(window_size, sigma, device="cpu")
    v_mu1, v_mu2, v_s12, v_s11 = _ref_maps(x, y, weight_cpu, window_size, mask)
    ref_dx, ref_dy = _ref_backward(
        1.0, x, y, v_mu1, v_mu2, v_s12, v_s11, weight_cpu, window_size)

    xn = x.npu().requires_grad_(True)
    yn = y.npu().requires_grad_(True)
    fused_ssim(xn, yn, window_size=window_size, sigma=sigma,
               mask=None if mask is None else mask.npu()).backward()

    d = float(torch.broadcast_to(_mask_b1hw(mask, x.shape[0]).float(), x.shape).sum()) if mask is not None \
        else float(x.numel())
    _assert_close("end-to-end dx", xn.grad, ref_dx, d, window_size)
    _assert_close("end-to-end dy", yn.grad, ref_dy, d, window_size)


def test_backward_grad_score_shape():
    x = torch.rand(1, 1, 4, 5).npu()
    y = (x + 0.1).contiguous()
    weight = _make_weight(7)
    _, v_mu1, v_mu2, v_s12, v_s11 = gsplat_c.fused_ssim_forward(x, y, weight, None, 7)
    good = torch.tensor([0.7], device=x.device)
    dx_ref, dy_ref = gsplat_c.fused_ssim_backward(
        good, x, y, weight, v_mu1, v_mu2, v_s12, v_s11, None, 7)

    bad = torch.tensor([0.7, 0.3], device=x.device)
    with pytest.raises(Exception):
        gsplat_c.fused_ssim_backward(bad, x, y, weight, v_mu1, v_mu2, v_s12, v_s11, None, 7)

    dx11, dy11 = gsplat_c.fused_ssim_backward(
        torch.tensor([[0.7]], device=x.device), x, y, weight, v_mu1, v_mu2, v_s12, v_s11, None, 7)
    assert torch.equal(dx11, dx_ref) and torch.equal(dy11, dy_ref)
