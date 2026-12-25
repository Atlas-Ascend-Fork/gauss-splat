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
from gauss_splat.ops import fused_ssim as fused_ssim_api

C1, C2 = 0.01 ** 2, 0.03 ** 2
WEIGHT_LEN = 16
SCORE_TOL = (3.0e-5, 3.0e-4)
DERIV_TOL = (3.0e-3, 3.0e-4)
ARCH35 = bool(getattr(gsplat_c, "use_arch35", False))
requires_arch35 = pytest.mark.skipif(not ARCH35, reason="arch35/A5 only")


# ---------------------------------------------------------------------------
# reference implementation (CPU)
# ---------------------------------------------------------------------------
def _sigma_for_window(window_size):
    return 1.5 if window_size == 11 else 0.75


def _make_weight(window_size, sigma=None):
    if sigma is None:
        sigma = _sigma_for_window(window_size)
    c = window_size // 2
    g = torch.tensor([math.exp(-0.5 * ((i - c) / sigma) ** 2) for i in range(window_size)],
                     dtype=torch.float32)
    w = torch.zeros(WEIGHT_LEN, dtype=torch.float32)
    w[:window_size] = g / g.sum()
    return w


def _filter(x, weight, window_size):
    k = int(window_size)
    g = weight[:k]
    w2d = torch.outer(g, g).reshape(1, 1, k, k)
    t = x.reshape(-1, 1, x.shape[-2], x.shape[-1])
    return F.conv2d(t, w2d, padding=k // 2).reshape_as(x)


def _moments(x, y, weight, window_size):
    u, v = _filter(x, weight, window_size), _filter(y, weight, window_size)
    xx, yy, xy = _filter(x * x, weight, window_size), _filter(y * y, weight, window_size), \
        _filter(x * y, weight, window_size)
    return u, v, xx, yy, xy


def _mask_norm(x, mask):
    if mask is not None:
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0).expand(x.shape[0], 1, *mask.shape)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(1)
    m = torch.ones_like(x) if mask is None else torch.broadcast_to(mask.float(), x.shape)
    d = m.sum()
    d_safe = torch.where(d > 0, d, torch.ones_like(d))
    inv_d = torch.where(d > 0, 1.0 / d_safe, torch.zeros_like(d))
    return m, inv_d


def _ref_forward(x, y, weight, window_size, mask=None):
    u, v, xx, yy, xy = _moments(x, y, weight, window_size)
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
    m, inv_d = _mask_norm(x, mask)
    return {"score": ((s * m).sum() * inv_d).reshape(1), "v_mu1": m * v_mu1 * inv_d,
            "v_mu2": m * v_mu2 * inv_d, "v_s12": m * v_s12 * inv_d, "v_s11": m * v_s11 * inv_d}


def _ref_ssim_map(x, y, weight, window_size):
    u, v, xx, yy, xy = _moments(x, y, weight, window_size)
    s = (2 * u * v + C1) * (2 * (xy - u * v) + C2) / \
        ((u * u + v * v + C1) * ((xx - u * u) + (yy - v * v) + C2))
    return s, u, v, xx, yy, xy


def _assert_close(name, actual, golden, atol, rtol):
    a = actual.detach().cpu().float()
    g = golden.detach().cpu().float()
    assert a.shape == g.shape, f"{name}: shape {tuple(a.shape)} != {tuple(g.shape)}"
    ratio = (a - g).abs() / (atol + rtol * g.abs())
    assert bool((ratio <= 1.0).all()), \
        f"{name}: max|diff|={float((a - g).abs().max()):.3e}, max ratio={float(ratio.max()):.3g}"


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


# ---------------------------------------------------------------------------
# forward / public API
# ---------------------------------------------------------------------------
@requires_arch35
@pytest.mark.parametrize("shape,window_size", [
    ((1, 1, 8, 9), 7),
    ((1, 3, 17, 31), 7),
    ((2, 3, 16, 32), 11),
    ((1, 2, 33, 65), 15),
    ((1, 1, 1, 1), 7),
    ((1, 2, 17, 300), 11),   # W > 256：多 x-tile / 右边界 tile
])
@pytest.mark.parametrize("mask_kind", [None, "HW", "BHW", "B1HW"])
def test_forward_score_matches_reference(shape, window_size, mask_kind):
    gen = torch.Generator().manual_seed(2026)
    x = torch.rand(*shape, generator=gen)
    y = torch.rand(*shape, generator=gen)
    mask = _mask(mask_kind, shape, gen)
    sigma = _sigma_for_window(window_size)
    gold = _ref_forward(x, y, _make_weight(window_size, sigma), window_size, mask)

    actual = fused_ssim_api.fused_ssim(x.npu(), y.npu(), window_size=window_size, sigma=sigma,
                                       mask=None if mask is None else mask.npu())
    assert actual.ndim == 0
    _assert_close("score", actual.reshape(1), gold["score"], *SCORE_TOL)


@requires_arch35
@pytest.mark.parametrize("shape,window_size", [((2, 2, 9, 11), 7), ((1, 3, 17, 33), 11), ((1, 2, 17, 300), 11)])
def test_forward_saved_maps_match_reference(shape, window_size):
    gen = torch.Generator().manual_seed(7)
    x = torch.rand(*shape, generator=gen)
    y = torch.rand(*shape, generator=gen)
    mask = _mask("B1HW", shape, gen)
    sigma = _sigma_for_window(window_size)
    weight = _make_weight(window_size, sigma)
    gold = _ref_forward(x, y, weight, window_size, mask)

    score, v_mu1, v_mu2, v_s12, v_s11 = gsplat_c.fused_ssim_forward(
        x.npu(), y.npu(), weight.npu(), mask.npu(), window_size)
    assert score.shape == (1,)
    for name, actual in (("score", score), ("v_mu1", v_mu1), ("v_mu2", v_mu2),
                         ("v_s12", v_s12), ("v_s11", v_s11)):
        _assert_close(name, actual, gold[name], *(SCORE_TOL if name == "score" else DERIV_TOL))


@requires_arch35
def test_identical_images():
    x = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(7))
    weight = _make_weight(7)
    score, v_mu1, v_mu2, v_s12, v_s11 = gsplat_c.fused_ssim_forward(
        x.npu(), x.clone().npu(), weight.npu(), None, 7)
    assert float(score.item()) == 1.0
    assert float(v_mu1.abs().max()) == 0.0 and float(v_mu2.abs().max()) == 0.0
    assert torch.equal(v_s12, -v_s11)
    assert float(fused_ssim_api.fused_ssim(x.npu(), x.clone().npu(), window_size=7).item()) == 1.0


@requires_arch35
@pytest.mark.parametrize("window_size", [7, 11, 15])
def test_identical_constant_images(window_size):
    # 回归：相同纯色图在所有灰度级上 score 必须精确为 1，梯度精确为 0
    for i in range(1, 101):
        value = i / 100.0
        x = torch.full((1, 1, 16, 16), value).npu().requires_grad_()
        y = x.detach().clone().requires_grad_()
        score = fused_ssim_api.fused_ssim(x, y, window_size=window_size)
        assert float(score.item()) == 1.0, f"value={value} window={window_size}"
        score.backward()
        assert float(x.grad.abs().max()) == 0.0 and float(y.grad.abs().max()) == 0.0, \
            f"value={value} window={window_size}"


@requires_arch35
def test_public_api_scalar_and_default_mask():
    gen = torch.Generator().manual_seed(11)
    x = torch.rand(1, 2, 9, 11, generator=gen).npu()
    y = torch.rand(1, 2, 9, 11, generator=gen).npu()
    mask = torch.rand(1, 1, 9, 11, generator=gen).npu()
    with_mask = fused_ssim_api.fused_ssim(x, y, window_size=7, mask=mask)
    no_mask = fused_ssim_api.fused_ssim(x, y, window_size=7)
    ones_mask = fused_ssim_api.fused_ssim(x, y, window_size=7, mask=torch.ones_like(mask))
    assert with_mask.ndim == 0 and no_mask.ndim == 0
    assert torch.equal(no_mask, ones_mask)
    for bad_mask in (torch.ones(9, 12, device=x.device), torch.ones(2, 9, 11, device=x.device)):
        with pytest.raises(ValueError, match="shape"):
            fused_ssim_api.fused_ssim(x, y, window_size=7, mask=bad_mask)


@requires_arch35
def test_public_api_chw_images():
    gen = torch.Generator().manual_seed(13)
    x = torch.rand(3, 9, 11, generator=gen).npu()
    y = torch.rand(3, 9, 11, generator=gen).npu()
    mask_hw = torch.rand(9, 11, generator=gen).npu()
    score_chw = fused_ssim_api.fused_ssim(x, y, window_size=7, mask=mask_hw)
    score_bchw = fused_ssim_api.fused_ssim(
        x.unsqueeze(0), y.unsqueeze(0), window_size=7, mask=mask_hw.unsqueeze(0).unsqueeze(0))
    assert score_chw.ndim == 0 and torch.equal(score_chw, score_bchw)

    xn = x.clone().requires_grad_(True)
    yn = y.clone().requires_grad_(True)
    fused_ssim_api.fused_ssim(xn, yn, window_size=7).backward()
    x4 = x.clone().unsqueeze(0).requires_grad_(True)
    y4 = y.clone().unsqueeze(0).requires_grad_(True)
    fused_ssim_api.fused_ssim(x4, y4, window_size=7).backward()
    assert xn.grad.shape == x.shape and yn.grad.shape == y.shape
    assert torch.equal(xn.grad, x4.grad[0]) and torch.equal(yn.grad, y4.grad[0])


def test_make_ssim_weight():
    dev = torch.device("npu", 0)
    for k in (1, 3, 5, 7, 9, 11, 13, 15):
        w = fused_ssim_api.make_ssim_weight(k, 0.75, dev)
        assert list(w.shape) == [WEIGHT_LEN] and abs(float(w.sum()) - 1.0) < 1e-6
        assert float(w[k:].abs().max()) == 0.0
    for k in (0, 16, 8, -1):
        with pytest.raises(ValueError):
            fused_ssim_api.make_ssim_weight(k, 0.75, dev)


# ---------------------------------------------------------------------------
# arch22 (Atlas A2/A3) dispatch path: CPU references replace the two bindings
# ---------------------------------------------------------------------------
@pytest.fixture
def arch22(monkeypatch):
    def fake_forward(img1, img2, weight, mask, window_size):
        assert mask is None
        return _ref_ssim_map(img1, img2, weight, window_size)

    def fake_backward(grad_map, img1, img2, weight, mu1, mu2, s12, s11, s22, window_size):
        return grad_map * 2.0, grad_map * 3.0

    monkeypatch.setattr(fused_ssim_api, "_USE_ARCH35", False)
    monkeypatch.setattr(gsplat_c, "fused_ssim_forward", fake_forward, raising=False)
    monkeypatch.setattr(gsplat_c, "fused_ssim_backward", fake_backward, raising=False)
    return fused_ssim_api


def test_arch22_score_and_grad_scatter(arch22):
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(2, 2, 9, 11, generator=gen)
    y = torch.rand(2, 2, 9, 11, generator=gen)
    xn = x.clone().requires_grad_(True)
    yn = y.clone().requires_grad_(True)
    score = arch22.fused_ssim(xn, yn, window_size=7, sigma=0.75)
    ssim_map = _ref_ssim_map(x, y, arch22.make_ssim_weight(7, 0.75, x.device), 7)[0]
    assert torch.allclose(score, ssim_map.mean(), atol=1e-6)
    score.backward()
    assert torch.allclose(xn.grad, torch.full_like(x, 2.0 / x.numel()))
    assert torch.allclose(yn.grad, torch.full_like(y, 3.0 / y.numel()))


def test_arch22_mask_rejected(arch22):
    x = torch.rand(1, 2, 5, 6, generator=torch.Generator().manual_seed(1))
    y = torch.rand(1, 2, 5, 6, generator=torch.Generator().manual_seed(2))
    for mask in (torch.ones(5, 6), torch.ones(1, 1, 5, 6)):
        with pytest.raises(ValueError, match="mask is not supported on arch22"):
            arch22.fused_ssim(x, y, window_size=7, sigma=0.75, mask=mask)
