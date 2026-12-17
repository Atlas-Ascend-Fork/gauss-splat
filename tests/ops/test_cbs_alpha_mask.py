# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CBS alpha 一等输出的数值自检（对标 docs/alphaMask.md §9 的验证要点 1/2/4，另加两项回归）。

1. alpha 语义：``alpha = (denom - wb) / denom``，空 tile（denom == 0）处 alpha == 0。
2. alpha VJP：只监督 alpha 时 opacity / means 的梯度非零且有限。
3. VJP 公式：``dL/ddenom += v_alpha * wb / denom^2`` 与等价的 weight 梯度通路逐值一致。
4. UB 无别名：``v_alpha = 0``（走 use_alpha_grad=1）与 ``v_alpha = None`` 的梯度一致。
5. 尾块梯度完整性：小场景（单个 tile 分块）的 opacity 梯度与有限差分一致。
"""

import unittest

import torch
import torch_npu  # noqa: F401  pylint: disable=unused-import

from gauss_splat import Rasterizer, CameraData, ConfigData, GaussianData

DEVICE = "npu:0"
WIDTH, HEIGHT = 320, 240


def make_splats(n=800, seed=0):
    """构造一个纯前景的合成场景（N-first 布局）。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    splats = {
        "means": (torch.randn(n, 3, generator=g) * 0.6).to(DEVICE),
        "quats": torch.zeros(n, 4, device=DEVICE),
        "scales": (torch.rand(n, 3, generator=g) * 0.02 + 0.005).to(DEVICE),
        "opacities": torch.sigmoid(torch.randn(n, generator=g) * 0.5 - 2.0).to(DEVICE),
        "sh": torch.zeros(n, 1, 3, device=DEVICE),
        "sigma": torch.tensor([1.0], dtype=torch.float32, device=DEVICE),
        "weight_background": torch.tensor([0.02], dtype=torch.float32, device=DEVICE),
    }
    splats["quats"][:, 0] = 1.0
    splats["sh"][:, 0, :] = torch.randn(n, 3, generator=g).abs().to(DEVICE) * 0.5
    for key in ("means", "quats", "scales", "opacities", "sh"):
        splats[key].requires_grad_(True)
    return splats


def to_gaussian_data(splats):
    colors = splats["sh"]
    return GaussianData(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"],
        opacities=splats["opacities"],
        features_dc=colors[:, :1, :].contiguous(),
        features_sh=colors[:, 1:, :].contiguous(),
        features_do=None,
        features_ro=None,
        sigma=splats.get("sigma", None),
        weight_background=splats.get("weight_background", None),
    )


def render(splats, use_weight_loss=False):
    """单相机 CBS 渲染，返回 (colors, depths, alphas, info)。"""
    camtoworlds = torch.eye(4, device=DEVICE)[None]
    camtoworlds[0, 2, 3] = -4.0
    ks = torch.eye(3, device=DEVICE)[None]
    ks[0, 0, 0] = ks[0, 1, 1] = 300.0
    ks[0, 0, 2] = WIDTH / 2
    ks[0, 1, 2] = HEIGHT / 2
    camera = CameraData(width=WIDTH, height=HEIGHT, w2c=torch.linalg.inv(camtoworlds), ks=ks)
    config = ConfigData(sh_degree=0, tile_size=16, render_mode="RGB+D",
                        bg_color=torch.zeros(3, device=DEVICE),
                        render_backend="cbs", use_weight_loss=use_weight_loss)
    return Rasterizer().rasterize(to_gaussian_data(splats), camera, config)


class TestCbsAlphaMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(0)

    def test_alpha_semantics(self):
        """alpha == (denom - wb) / denom；空 tile 处 alpha 精确为 0。"""
        splats = make_splats()
        colors, depths, alphas, info = render(splats)
        wb = splats["weight_background"].item()
        self.assertEqual(alphas.shape, colors.shape[:-1] + (1,))
        self.assertTrue(torch.isfinite(alphas).all().item())
        denom = info["weight"]
        nonempty = denom > 1e-8
        self.assertTrue(nonempty.any().item(), "synthetic scene rendered nothing")
        alpha_ref = (denom - wb) / denom
        err = (alphas[nonempty] - alpha_ref[nonempty]).abs().max().item()
        self.assertLess(err, 2e-3, f"alpha formula mismatch: max|err|={err}")
        if (~nonempty).any():
            self.assertEqual(alphas[~nonempty].abs().max().item(), 0.0,
                             "empty tile alpha must be exactly 0")

    def test_alpha_vjp_is_nonzero(self):
        """只监督 alpha 也能回传到 opacity / means。"""
        splats = make_splats()
        colors, depths, alphas, info = render(splats)
        (alphas - 0.5).abs().mean().backward()
        for key in ("opacities", "means"):
            grad = splats[key].grad
            self.assertTrue(torch.isfinite(grad).all().item(), f"{key} grad not finite")
            self.assertGreater(grad.abs().max().item(), 0.0, f"{key} grad is zero")

    def test_alpha_vjp_matches_weight_path(self):
        """alpha = 1 - wb/denom，故 v_weight = v_alpha*wb/denom^2 的梯度应与 alpha 通路一致。"""
        splats = make_splats()
        colors, depths, alphas, info = render(splats)
        wb = splats["weight_background"].item()
        v_alpha = torch.sign(alphas.detach() - 0.5) / alphas.numel()
        (alphas - 0.5).abs().mean().backward()
        alpha_path = {k: splats[k].grad.detach().clone() for k in ("means", "opacities", "sh")}

        splats = make_splats()
        colors, depths, alphas, info = render(splats, use_weight_loss=True)
        denom = info["weight"].detach()
        coeff = v_alpha * wb / (denom * denom).clamp_min(1e-12)
        (info["weight"] * coeff).sum().backward()
        for key, ref in alpha_path.items():
            got = splats[key].grad.detach()
            rel = ((ref - got).abs().max() / (ref.abs().max() + 1e-12)).item()
            self.assertLess(rel, 5e-3, f"alpha VJP mismatch on {key}: rel={rel}")

    def test_zero_valpha_keeps_colour_path(self):
        """v_alpha 全零时梯度必须与不传 v_alpha 完全一致（UB 别名回归）。"""
        grads = {}
        for tag, zero_alpha in (("none", False), ("zeros", True)):
            splats = make_splats()
            colors, depths, alphas, info = render(splats)
            loss = (colors - 0.3).abs().mean()
            if zero_alpha:
                # 0 * alpha 让 autograd 传入全零 v_alpha，从而走 use_alpha_grad=1 路径
                loss = loss + 0.0 * alphas.sum()
            loss.backward()
            grads[tag] = {k: splats[k].grad.detach().clone()
                          for k in ("means", "opacities", "sh", "scales")}
        for key, ref in grads["none"].items():
            got = grads["zeros"][key]
            rel = ((ref - got).abs().max() / (ref.abs().max() + 1e-12)).item()
            self.assertLess(rel, 1e-3, f"zero v_alpha changed grad[{key}]: rel={rel}")

    def test_tail_chunk_gradient_matches_finite_difference(self):
        """小场景只有一个 tile 分块：尾块 DMA 被误跳过时梯度会整体缺失。"""
        splats = make_splats(n=120, seed=7)
        colors, depths, alphas, info = render(splats)
        (colors ** 2).mean().backward()
        auto = splats["opacities"].grad.detach().clone()
        base = splats["opacities"].detach().clone()
        eps = 1e-2
        for idx in (0, 17, 55, 119):
            values = []
            for sign in (1.0, -1.0):
                probe = make_splats(n=120, seed=7)
                with torch.no_grad():
                    probe["opacities"] = base.clone()
                    probe["opacities"][idx] += sign * eps
                image, _, _, _ = render(probe)
                values.append((image ** 2).mean().item())
            fd = (values[0] - values[1]) / (2 * eps)
            scale = max(abs(fd), abs(auto[idx].item()), 1e-8)
            rel = abs(auto[idx].item() - fd) / scale
            self.assertLess(rel, 5e-2, f"dopacity[{idx}] autograd={auto[idx].item():.3e} fd={fd:.3e}")


if __name__ == "__main__":
    unittest.main()
