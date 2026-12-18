# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Formal pytest suite for quat_to_rotmat (forward / backward / autograd).

Operator facts (operators/quat_to_rotmat/docs/spec_fwd.yaml & spec_bwd.yaml):
  * interface: ``gauss_splat.gsplat_c.quat_to_rotmat_fwd(quat) -> rotmat``,
    ``gauss_splat.gsplat_c.quat_to_rotmat_bwd(quat, v_rotmat) -> v_quat`` and the
    autograd entry ``gauss_splat.quat_to_rotmat``.
  * layout: ``quat`` / ``v_quat`` are ``(B, 4, N)`` wxyz channel-first, ``rotmat`` /
    ``v_rotmat`` are ``(B, 3, 3, N)``; float32 NPU contiguous only.
  * safe normalize: ``norm_sq < 1e-7f`` (FP32, strict) degenerates to an exact identity
    matrix in fwd and exact ``+0.0`` in bwd.  The degenerate branch takes priority over
    IEEE NaN/Inf propagation.
  * tolerance: fwd ``atol = rtol = 1e-5``; bwd ``atol = 1e-5 * S + 1e-4 * |golden|`` with
    ``S = max(1, ||v_rotmat||_inf) * max(1, inv_s_max)`` computed over the whole tensor.
    Degenerate samples are judged bitwise; non-finite values must match by value.

The reference implementation below is an independent CPU float64 implementation of the
same mathematical contract (it only shares the FP32 branch decision with the kernel).
"""

import math

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401  (registers the npu device)

import gauss_splat
from gauss_splat.gsplat_c import quat_to_rotmat_bwd, quat_to_rotmat_fwd

DEVICE = torch.device("npu:0")

EPS_F32 = np.float32(1e-7)
FWD_ATOL = 1e-5
FWD_RTOL = 1e-5
BWD_ATOL_BASE = 1e-5
BWD_RTOL = 1e-4

BIT_ONE_F32 = np.uint32(0x3F800000)
BIT_ZERO_F32 = np.uint32(0x00000000)

# (B, N) shapes: minimal, non-64-aligned tails, multi-batch, large N.
SHAPES = [
    (1, 1),
    (3, 5),
    (2, 17),
    (4, 8192),
    (16, 65),
    (1, 131072),
]


# ---------------------------------------------------------------------------
# Independent CPU float64 reference
# ---------------------------------------------------------------------------


def _as_quat_f32(quat):
    q = np.ascontiguousarray(np.asarray(quat, dtype=np.float32))
    if q.ndim != 3 or q.shape[1] != 4:
        raise ValueError(f"quat must have shape (B, 4, N), got {q.shape}")
    return q


def _as_rotmat_f32(v_rotmat):
    g = np.ascontiguousarray(np.asarray(v_rotmat, dtype=np.float32))
    if g.ndim != 4 or g.shape[1] != 3 or g.shape[2] != 3:
        raise ValueError(f"v_rotmat must have shape (B, 3, 3, N), got {g.shape}")
    return g


def _safe_normalize(quat):
    """FP32 norm_sq branch decision + float64 safe-normalize quantities.

    Returns (q32, q64, norm_sq_f32, degenerate, inv_s, qhat).
    """
    q32 = _as_quat_f32(quat)
    w, x, y, z = q32[:, 0, :], q32[:, 1, :], q32[:, 2, :], q32[:, 3, :]
    # Branch decision uses the FP32 accumulation order w -> x -> y -> z.
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        ns = w * w
        ns = ns + x * x
        ns = ns + y * y
        ns = ns + z * z
    ns = ns.astype(np.float32, copy=False)
    degen = ns < EPS_F32  # strict; NaN comparison is false -> normalize branch

    ns64 = ns.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_s = np.where(degen, 0.0, 1.0 / np.sqrt(ns64))

    q64 = q32.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        qhat = np.stack(
            [
                np.where(degen, 1.0, q64[:, 0, :] * inv_s),
                np.where(degen, 0.0, q64[:, 1, :] * inv_s),
                np.where(degen, 0.0, q64[:, 2, :] * inv_s),
                np.where(degen, 0.0, q64[:, 3, :] * inv_s),
            ],
            axis=1,
        )
    return q32, q64, ns, degen, inv_s, qhat


def ref_fwd(quat):
    """CPU float64 forward reference. Returns (rotmat, degenerate, norm_sq_f32, inv_s)."""
    _, _, ns, degen, inv_s, qhat = _safe_normalize(quat)
    wh, xh, yh, zh = qhat[:, 0, :], qhat[:, 1, :], qhat[:, 2, :], qhat[:, 3, :]
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        r00 = 1.0 - 2.0 * (yh * yh + zh * zh)
        r01 = 2.0 * (xh * yh - wh * zh)
        r02 = 2.0 * (xh * zh + wh * yh)
        r10 = 2.0 * (xh * yh + wh * zh)
        r11 = 1.0 - 2.0 * (xh * xh + zh * zh)
        r12 = 2.0 * (yh * zh - wh * xh)
        r20 = 2.0 * (xh * zh - wh * yh)
        r21 = 2.0 * (yh * zh + wh * xh)
        r22 = 1.0 - 2.0 * (xh * xh + yh * yh)

    rotmat = np.stack(
        [
            np.stack([r00, r01, r02], axis=1),
            np.stack([r10, r11, r12], axis=1),
            np.stack([r20, r21, r22], axis=1),
        ],
        axis=1,
    )
    identity = np.eye(3, dtype=np.float64)[None, :, :, None]
    rotmat = np.where(degen[:, None, None, :], identity, rotmat)
    return rotmat, degen, ns, inv_s


def ref_bwd(quat, v_rotmat):
    """CPU float64 backward reference. Returns (v_quat, degenerate, norm_sq_f32, inv_s)."""
    q32, q64, ns, degen, inv_s, qhat = _safe_normalize(quat)
    g32 = _as_rotmat_f32(v_rotmat)
    if g32.shape[0] != q32.shape[0] or g32.shape[3] != q32.shape[2]:
        raise ValueError(f"quat shape {q32.shape} and v_rotmat shape {g32.shape} B/N mismatch")

    w, x, y, z = q64[:, 0, :], q64[:, 1, :], q64[:, 2, :], q64[:, 3, :]
    wh, xh, yh, zh = qhat[:, 0, :], qhat[:, 1, :], qhat[:, 2, :], qhat[:, 3, :]

    g = g32.astype(np.float64)
    g00, g01, g02 = g[:, 0, 0, :], g[:, 0, 1, :], g[:, 0, 2, :]
    g10, g11, g12 = g[:, 1, 0, :], g[:, 1, 1, :], g[:, 1, 2, :]
    g20, g21, g22 = g[:, 2, 0, :], g[:, 2, 1, :], g[:, 2, 2, :]

    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        gw = (
            g01 * (-2.0 * zh)
            + g02 * (2.0 * yh)
            + g10 * (2.0 * zh)
            + g12 * (-2.0 * xh)
            + g20 * (-2.0 * yh)
            + g21 * (2.0 * xh)
        )
        gx = (
            g01 * (2.0 * yh)
            + g02 * (2.0 * zh)
            + g10 * (2.0 * yh)
            + g11 * (-4.0 * xh)
            + g12 * (-2.0 * wh)
            + g20 * (2.0 * zh)
            + g21 * (2.0 * wh)
            + g22 * (-4.0 * xh)
        )
        gy = (
            g00 * (-4.0 * yh)
            + g01 * (2.0 * xh)
            + g02 * (2.0 * wh)
            + g10 * (2.0 * xh)
            + g12 * (2.0 * zh)
            + g20 * (-2.0 * wh)
            + g21 * (2.0 * zh)
            + g22 * (-4.0 * yh)
        )
        gz = (
            g00 * (-4.0 * zh)
            + g01 * (-2.0 * wh)
            + g02 * (2.0 * xh)
            + g10 * (2.0 * wh)
            + g11 * (-4.0 * zh)
            + g12 * (2.0 * yh)
            + g20 * (2.0 * xh)
            + g21 * (2.0 * yh)
        )
        q_dot_g = w * gw + x * gx + y * gy + z * gz
        inv_s3 = inv_s * inv_s * inv_s
        vw = gw * inv_s - w * q_dot_g * inv_s3
        vx = gx * inv_s - x * q_dot_g * inv_s3
        vy = gy * inv_s - y * q_dot_g * inv_s3
        vz = gz * inv_s - z * q_dot_g * inv_s3

    v_quat = np.stack(
        [
            np.where(degen, 0.0, vw),
            np.where(degen, 0.0, vx),
            np.where(degen, 0.0, vy),
            np.where(degen, 0.0, vz),
        ],
        axis=1,
    )
    return v_quat, degen, ns, inv_s


def _bwd_scale(quat, v_rotmat):
    """S = max(1, ||v_rotmat||_inf) * max(1, inv_s_max), ignoring non-finite entries."""
    _, _, ns, _, _, _ = _safe_normalize(quat)
    ns64 = ns.astype(np.float64)
    finite_ns = np.isfinite(ns64)
    if np.any(finite_ns):
        inv_s_max = float(np.max(1.0 / np.sqrt(np.maximum(ns64[finite_ns], 1e-7))))
    else:
        inv_s_max = 1.0
    g = _as_rotmat_f32(v_rotmat).astype(np.float64)
    g_abs = np.abs(g)
    g_abs = g_abs[np.isfinite(g_abs)]
    g_max = float(g_abs.max()) if g_abs.size else 0.0
    S = max(1.0, g_max) * max(1.0, inv_s_max)
    return S, BWD_ATOL_BASE * S


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------


def _to_numpy(tensor):
    return np.ascontiguousarray(tensor.detach().cpu().numpy())


def _run_fwd(quat_np):
    t = torch.from_numpy(np.ascontiguousarray(quat_np, dtype=np.float32)).to(DEVICE)
    return quat_to_rotmat_fwd(t)


def _run_bwd(quat_np, v_rotmat_np):
    q = torch.from_numpy(np.ascontiguousarray(quat_np, dtype=np.float32)).to(DEVICE)
    v = torch.from_numpy(np.ascontiguousarray(v_rotmat_np, dtype=np.float32)).to(DEVICE)
    return quat_to_rotmat_bwd(q, v)


def _assert_nonfinite_match(gold, act, mask, label):
    if not np.any(mask):
        return
    ok = (
        (np.isnan(gold) & np.isnan(act))
        | (np.isposinf(gold) & np.isposinf(act))
        | (np.isneginf(gold) & np.isneginf(act))
    )
    bad = mask & ~ok
    assert not np.any(bad), (
        f"{label}: {int(np.count_nonzero(bad))} non-finite mismatch(es), "
        f"first at {tuple(int(v) for v in np.argwhere(bad)[0])}: "
        f"golden={gold[tuple(np.argwhere(bad)[0])]!r} actual={act[tuple(np.argwhere(bad)[0])]!r}"
    )


def _check_fwd(actual, quat, label="fwd"):
    act = _to_numpy(actual)
    gold, degen, _, _ = ref_fwd(quat)
    assert act.dtype == np.float32, f"{label}: dtype {act.dtype} != float32"
    assert act.shape == gold.shape, f"{label}: shape {act.shape} != {gold.shape}"

    # Degenerate samples: bitwise identity (diag 0x3F800000, off-diag 0x00000000).
    if np.any(degen):
        bits = act.view(np.uint32).transpose(0, 3, 1, 2)[degen]
        diag = np.eye(3, dtype=bool)
        assert np.all(bits[:, diag] == BIT_ONE_F32), f"{label}: degenerate diagonal not bitwise 1.0"
        assert np.all(bits[:, ~diag] == BIT_ZERO_F32), f"{label}: degenerate off-diagonal not bitwise +0.0"

    nondeg = ~degen
    elem_mask = np.broadcast_to(nondeg[:, None, None, :], gold.shape)
    gold_nf = ~np.isfinite(gold)
    _assert_nonfinite_match(gold, act, elem_mask & gold_nf, label)

    finite_mask = elem_mask & ~gold_nf
    act64 = act.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(act64 - gold)
        tol = FWD_ATOL + FWD_RTOL * np.abs(gold)
        bad = finite_mask & ~(diff <= tol)
    if np.any(bad):
        idx = tuple(int(v) for v in np.argwhere(bad)[0])
        raise AssertionError(
            f"{label}: {int(np.count_nonzero(bad))} fwd tolerance failure(s), first at {idx}: "
            f"golden={gold[idx]!r} actual={act64[idx]!r} diff={diff[idx]!r} tol={tol[idx]!r}"
        )


def _check_bwd(actual, quat, v_rotmat, label="bwd"):
    act = _to_numpy(actual)
    gold, degen, _, _ = ref_bwd(quat, v_rotmat)
    S, atol = _bwd_scale(quat, v_rotmat)
    assert act.dtype == np.float32, f"{label}: dtype {act.dtype} != float32"
    assert act.shape == gold.shape, f"{label}: shape {act.shape} != {gold.shape}"

    # Degenerate samples: bitwise +0.0 in all four channels.
    if np.any(degen):
        bits = act.view(np.uint32).transpose(0, 2, 1)[degen]
        assert np.all(bits == BIT_ZERO_F32), f"{label}: degenerate v_quat not bitwise +0.0"

    nondeg = ~degen
    elem_mask = np.broadcast_to(nondeg[:, None, :], gold.shape)
    gold_nf = ~np.isfinite(gold)
    _assert_nonfinite_match(gold, act, elem_mask & gold_nf, label)

    finite_mask = elem_mask & ~gold_nf
    act64 = act.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(act64 - gold)
        tol = atol + BWD_RTOL * np.abs(gold)
        bad = finite_mask & ~(diff <= tol)
    if np.any(bad):
        idx = tuple(int(v) for v in np.argwhere(bad)[0])
        raise AssertionError(
            f"{label}: {int(np.count_nonzero(bad))} bwd tolerance failure(s), first at {idx}: "
            f"S={S:.6g} atol={atol:.6g} golden={gold[idx]!r} actual={act64[idx]!r} "
            f"diff={diff[idx]!r} tol={tol[idx]!r}"
        )


def _random_quat(B, N, seed):
    rng = np.random.RandomState(seed)
    return rng.standard_normal((B, 4, N)).astype(np.float32)


def _random_rotmat(B, N, seed):
    rng = np.random.RandomState(seed)
    return rng.standard_normal((B, 3, 3, N)).astype(np.float32)


# ---------------------------------------------------------------------------
# Forward / backward shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B,N", SHAPES)
def test_fwd_shapes(B, N):
    quat = _random_quat(B, N, seed=1000 + B * 100003 + N)
    out = _run_fwd(quat)
    _check_fwd(out, quat, label=f"fwd(B={B},N={N})")


@pytest.mark.parametrize("B,N", SHAPES)
def test_bwd_shapes(B, N):
    quat = _random_quat(B, N, seed=2000 + B * 100003 + N)
    v_rotmat = _random_rotmat(B, N, seed=3000 + B * 100003 + N)
    out = _run_bwd(quat, v_rotmat)
    _check_bwd(out, quat, v_rotmat, label=f"bwd(B={B},N={N})")


# ---------------------------------------------------------------------------
# Degenerate branch (bitwise) and near-threshold branch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fill", [0.0, 1e-4])
def test_degenerate_all_zero_and_1e4_bitwise(fill):
    B, N = 2, 9
    quat = np.full((B, 4, N), fill, dtype=np.float32)
    _, degen, _, _ = ref_fwd(quat)
    assert np.all(degen), "test input must be degenerate"

    out = _run_fwd(quat)
    _check_fwd(out, quat, label=f"fwd-degenerate-{fill}")
    arr = _to_numpy(out).view(np.uint32)
    eye_bits = np.zeros((3, 3), dtype=np.uint32)
    np.fill_diagonal(eye_bits, BIT_ONE_F32)
    expected_bits = np.broadcast_to(eye_bits[None, :, :, None], out.shape)
    assert np.array_equal(arr, expected_bits), "fwd degenerate must be bitwise identity"

    # Degenerate branch has priority over NaN/Inf in v_rotmat.
    v_rotmat = _random_rotmat(B, N, seed=7)
    v_rotmat[0, 0, 0, 1] = np.nan
    v_rotmat[0, 1, 2, 2] = np.inf
    v_rotmat[1, 2, 1, 5] = -np.inf
    vq = _run_bwd(quat, v_rotmat)
    _check_bwd(vq, quat, v_rotmat, label=f"bwd-degenerate-{fill}")
    assert np.all(_to_numpy(vq).view(np.uint32) == BIT_ZERO_F32), (
        "bwd degenerate must be bitwise +0.0 regardless of v_rotmat"
    )


def test_mixed_degenerate_and_normal_samples():
    B, N = 2, 6
    quat = _random_quat(B, N, seed=42)
    quat[0, :, 0] = 0.0
    quat[0, :, 2] = 1e-4
    quat[1, :, 4] = -1e-4
    _, degen, _, _ = ref_fwd(quat)
    assert int(np.count_nonzero(degen)) == 3

    out = _run_fwd(quat)
    _check_fwd(out, quat, label="fwd-mixed-degenerate")

    v_rotmat = _random_rotmat(B, N, seed=43)
    vq = _run_bwd(quat, v_rotmat)
    _check_bwd(vq, quat, v_rotmat, label="bwd-mixed-degenerate")


def test_near_threshold_2e4_is_non_degenerate():
    B, N = 2, 5
    quat = np.full((B, 4, N), 2e-4, dtype=np.float32)
    _, degen, ns, _ = ref_fwd(quat)
    assert not np.any(degen), "norm_sq = 1.6e-7 > 1e-7f must take the normalize branch"
    assert np.all(ns > EPS_F32)

    out = _run_fwd(quat)
    _check_fwd(out, quat, label="fwd-near-threshold")
    expected = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    expected_full = np.broadcast_to(expected[None, :, :, None], _to_numpy(out).shape)
    np.testing.assert_allclose(_to_numpy(out), expected_full, atol=FWD_ATOL, rtol=FWD_RTOL)

    v_rotmat = _random_rotmat(B, N, seed=11)
    vq = _run_bwd(quat, v_rotmat)
    _check_bwd(vq, quat, v_rotmat, label="bwd-near-threshold")
    assert np.max(np.abs(_to_numpy(vq))) > 1e-2, "2e-4 input must not be misrouted to degenerate zero"


# ---------------------------------------------------------------------------
# NaN / +-Inf propagation
# ---------------------------------------------------------------------------


def test_nan_inf_propagation():
    B, N = 2, 4
    rng = np.random.RandomState(123)
    quat = rng.standard_normal((B, 4, N)).astype(np.float32)
    # (0,0) normal, (1,3) normal
    quat[0, 0, 1] = np.nan               # single NaN in w
    quat[0, 1, 2] = np.inf               # single +Inf in w
    quat[0, 2, 3] = -np.inf              # single -Inf in w
    quat[1, :, 0] = np.inf               # all +Inf
    quat[1, :, 1] = np.nan               # all NaN
    quat[1, :, 2] = -np.inf              # all -Inf

    out = _run_fwd(quat)
    _check_fwd(out, quat, label="fwd-nan-inf")
    arr = _to_numpy(out)
    assert np.all(np.isfinite(arr[0, :, :, 0])), "finite sample must stay finite"
    assert np.all(np.isfinite(arr[1, :, :, 3])), "finite sample must stay finite"
    assert np.all(np.isnan(arr[0, :, :, 1])), "NaN quat sample must propagate NaN"
    assert np.all(np.isnan(arr[1, :, :, 1])), "all-NaN quat sample must propagate NaN"

    v_rotmat = rng.standard_normal((B, 3, 3, N)).astype(np.float32)
    vq = _run_bwd(quat, v_rotmat)
    _check_bwd(vq, quat, v_rotmat, label="bwd-nan-inf")
    arrv = _to_numpy(vq)
    assert np.all(np.isfinite(arrv[0, :, 0]))
    assert np.all(np.isfinite(arrv[1, :, 3]))
    assert np.all(np.isnan(arrv[0, :, 1]))
    assert np.all(np.isnan(arrv[1, :, 1]))

    # NaN in v_rotmat (G00) propagates to all four channels of that sample.
    quat_clean = rng.standard_normal((2, 4, 5)).astype(np.float32)
    quat_clean[0, :, 0] = 0.5
    v_bad = rng.standard_normal((2, 3, 3, 5)).astype(np.float32)
    v_bad[0, 0, 0, 0] = np.nan
    vq_bad = _run_bwd(quat_clean, v_bad)
    _check_bwd(vq_bad, quat_clean, v_bad, label="bwd-nan-vrotmat")
    assert np.all(np.isnan(_to_numpy(vq_bad)[0, :, 0]))
    assert np.all(np.isfinite(_to_numpy(vq_bad)[1, :, 0]))


# ---------------------------------------------------------------------------
# Anchor and backward analytic consistency
# ---------------------------------------------------------------------------


def test_anchor_120deg_cyclic_permutation():
    # qhat = (0.5, 0.5, 0.5, 0.5) -> 120-degree rotation = cyclic permutation matrix.
    expected = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    for tag, fill in (("unit", 0.5), ("unnormalized", 2.0)):
        quat = np.full((1, 4, 1), fill, dtype=np.float32)
        out = _run_fwd(quat)
        _check_fwd(out, quat, label=f"anchor-fwd-{tag}")
        arr = _to_numpy(out)
        np.testing.assert_allclose(arr[0, :, :, 0], expected, atol=FWD_ATOL, rtol=FWD_RTOL)

        rot = arr[0, :, :, 0].astype(np.float64)
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-5)

        v_rotmat = _random_rotmat(1, 1, seed=5)
        vq = _run_bwd(quat, v_rotmat)
        _check_bwd(vq, quat, v_rotmat, label=f"anchor-bwd-{tag}")


def _fwd_single_f64(q):
    """Float64 forward for one quaternion (no FP32 cast), used by finite differences."""
    w, x, y, z = (float(v) for v in q)
    ns = w * w + x * x + y * y + z * z
    inv = 1.0 / math.sqrt(ns)
    wh, xh, yh, zh = w * inv, x * inv, y * inv, z * inv
    return np.array(
        [
            1.0 - 2.0 * (yh * yh + zh * zh),
            2.0 * (xh * yh - wh * zh),
            2.0 * (xh * zh + wh * yh),
            2.0 * (xh * yh + wh * zh),
            1.0 - 2.0 * (xh * xh + zh * zh),
            2.0 * (yh * zh - wh * xh),
            2.0 * (xh * zh - wh * yh),
            2.0 * (yh * zh + wh * xh),
            1.0 - 2.0 * (xh * xh + yh * yh),
        ],
        dtype=np.float64,
    ).reshape(3, 3)


def test_bwd_matches_finite_difference():
    rng = np.random.RandomState(77)
    B, N = 1, 4
    quat64 = rng.standard_normal((B, 4, N))
    quat64 /= np.linalg.norm(quat64, axis=1, keepdims=True)
    quat = quat64.astype(np.float32)
    v_rotmat = rng.standard_normal((B, 3, 3, N)).astype(np.float32)

    # Analytic float64 reference.
    v_ref, _, _, _ = ref_bwd(quat, v_rotmat)

    # Central finite difference of <G, R(q)> using float64 forward.
    eps = 1e-6
    q64 = quat.astype(np.float64)
    g64 = v_rotmat.astype(np.float64)
    fd = np.zeros_like(q64)
    for b in range(B):
        for n in range(N):
            for c in range(4):
                qp = q64[b, :, n].copy()
                qm = q64[b, :, n].copy()
                qp[c] += eps
                qm[c] -= eps
                lp = float(np.sum(g64[b, :, :, n] * _fwd_single_f64(qp)))
                lm = float(np.sum(g64[b, :, :, n] * _fwd_single_f64(qm)))
                fd[b, c, n] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(fd, v_ref, rtol=1e-4, atol=1e-5)

    # NPU bwd matches both the analytic golden and (within scaled tolerance) the finite difference.
    vq = _run_bwd(quat, v_rotmat)
    _check_bwd(vq, quat, v_rotmat, label="bwd-finite-diff")
    _, atol = _bwd_scale(quat, v_rotmat)
    np.testing.assert_allclose(_to_numpy(vq), fd, atol=atol, rtol=BWD_RTOL)


def test_bwd_invariants():
    B, N = 2, 8
    rng = np.random.RandomState(314)
    quat64 = rng.standard_normal((B, 4, N))
    quat64 /= np.linalg.norm(quat64, axis=1, keepdims=True)
    quat = quat64.astype(np.float32)
    v_rotmat = rng.standard_normal((B, 3, 3, N)).astype(np.float32)

    vq_out = _run_bwd(quat, v_rotmat)
    _check_bwd(vq_out, quat, v_rotmat, label="bwd-invariants")
    vq = _to_numpy(vq_out)

    # v_quat orthogonal to qhat.
    qhat = quat.astype(np.float64) / np.linalg.norm(
        quat.astype(np.float64), axis=1, keepdims=True
    )
    dots = np.sum(vq.astype(np.float64) * qhat, axis=1)
    scale = max(1.0, float(np.max(np.abs(vq))))
    assert np.max(np.abs(dots)) <= 1e-4 * scale

    # Linear zero element: zero upstream gradient -> zero v_quat.
    vq_zero = _to_numpy(_run_bwd(quat, np.zeros_like(v_rotmat)))
    assert np.all(vq_zero == 0.0)

    # Homogeneity: v_quat(s * q, G) == v_quat(q, G) / s for s > 0.
    s = 3.0
    vq_scaled = _to_numpy(_run_bwd(quat * np.float32(s), v_rotmat))
    np.testing.assert_allclose(vq_scaled * s, vq, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Autograd wrapper and non-contiguous inputs
# ---------------------------------------------------------------------------


def test_autograd_matches_direct_bwd():
    B, N = 3, 17
    quat_np = _random_quat(B, N, seed=2026)
    v_np = _random_rotmat(B, N, seed=2027)

    quat = torch.from_numpy(quat_np).to(DEVICE).requires_grad_(True)
    v = torch.from_numpy(v_np).to(DEVICE)

    rotmat = gauss_splat.quat_to_rotmat(quat)
    assert rotmat.shape == (B, 3, 3, N)
    _check_fwd(rotmat, quat_np, label="autograd-fwd")

    loss = (rotmat * v).sum()
    loss.backward()
    assert quat.grad is not None and quat.grad.shape == (B, 4, N)

    direct = _to_numpy(quat_to_rotmat_bwd(quat.detach(), v))
    grad = _to_numpy(quat.grad)
    np.testing.assert_allclose(grad, direct, atol=1e-6, rtol=0.0)
    _check_bwd(quat.grad, quat_np, v_np, label="autograd-bwd")


def test_noncontiguous_input_wrapper():
    B, N = 2, 13
    rng = np.random.RandomState(99)
    base = rng.standard_normal((B, N, 4)).astype(np.float32)
    quat_np = np.ascontiguousarray(base.transpose(0, 2, 1))

    # Non-contiguous logical (B, 4, N) input: transpose of a (B, N, 4) buffer.
    t_nc = torch.from_numpy(base).to(DEVICE).transpose(1, 2)
    assert not t_nc.is_contiguous()

    out_nc = gauss_splat.quat_to_rotmat(t_nc)
    _check_fwd(out_nc, quat_np, label="noncontig-wrapper-fwd")
    out_contig = quat_to_rotmat_fwd(torch.from_numpy(quat_np).to(DEVICE))
    np.testing.assert_allclose(_to_numpy(out_nc), _to_numpy(out_contig), atol=0.0, rtol=0.0)

    # Autograd path with non-contiguous quat and non-contiguous upstream gradient.
    base_t = torch.from_numpy(base.copy()).to(DEVICE).requires_grad_(True)
    t_nc_grad = base_t.transpose(1, 2)
    assert not t_nc_grad.is_contiguous()

    v_base = rng.standard_normal((B, 3, N, 3)).astype(np.float32)
    v_nc = torch.from_numpy(v_base).to(DEVICE).transpose(2, 3)
    assert not v_nc.is_contiguous()
    v_np = np.ascontiguousarray(v_base.transpose(0, 1, 3, 2))

    rot_nc = gauss_splat.quat_to_rotmat(t_nc_grad)
    _check_fwd(rot_nc, quat_np, label="noncontig-wrapper-autograd-fwd")
    loss = (rot_nc * v_nc).sum()
    loss.backward()

    expected_grad = _to_numpy(
        quat_to_rotmat_bwd(
            torch.from_numpy(quat_np).to(DEVICE),
            torch.from_numpy(v_np).to(DEVICE),
        )
    )
    actual_grad = _to_numpy(base_t.grad).transpose(0, 2, 1)
    np.testing.assert_allclose(actual_grad, expected_grad, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# Binding validation errors (gsplat_c rejects invalid arguments)
# ---------------------------------------------------------------------------


def test_binding_validation_errors():
    ok_quat = torch.randn(2, 4, 5, device=DEVICE)
    ok_v = torch.randn(2, 3, 3, 5, device=DEVICE)

    # Non-NPU tensors.
    with pytest.raises(RuntimeError, match="NPU tensor"):
        quat_to_rotmat_fwd(ok_quat.cpu())
    with pytest.raises(RuntimeError, match="NPU tensor"):
        quat_to_rotmat_bwd(ok_quat.cpu(), ok_v)
    with pytest.raises(RuntimeError, match="NPU tensor"):
        quat_to_rotmat_bwd(ok_quat, ok_v.cpu())

    # Non-float32 tensors.
    with pytest.raises(RuntimeError, match="float32"):
        quat_to_rotmat_fwd(ok_quat.half())
    with pytest.raises(RuntimeError, match="float32"):
        quat_to_rotmat_fwd(ok_quat.bfloat16())
    with pytest.raises(RuntimeError, match="float32"):
        quat_to_rotmat_bwd(ok_quat.half(), ok_v)
    with pytest.raises(RuntimeError, match="float32"):
        quat_to_rotmat_bwd(ok_quat, ok_v.half())

    # Invalid rank / channel shape / empty dims.
    with pytest.raises(RuntimeError, match="shape"):
        quat_to_rotmat_fwd(torch.randn(4, 5, device=DEVICE))
    with pytest.raises(RuntimeError, match="shape"):
        quat_to_rotmat_fwd(torch.randn(2, 3, 5, device=DEVICE))
    with pytest.raises(RuntimeError, match="shape"):
        quat_to_rotmat_fwd(torch.randn(2, 4, 5, 1, device=DEVICE))
    with pytest.raises(RuntimeError, match="shape"):
        quat_to_rotmat_bwd(ok_quat, torch.randn(2, 3, 4, 5, device=DEVICE))
    with pytest.raises(RuntimeError, match="shape"):
        quat_to_rotmat_bwd(ok_quat, torch.randn(2, 3, 3, device=DEVICE))
    with pytest.raises(RuntimeError, match=">= 1"):
        quat_to_rotmat_fwd(torch.randn(0, 4, 5, device=DEVICE))
    with pytest.raises(RuntimeError, match=">= 1"):
        quat_to_rotmat_fwd(torch.randn(2, 4, 0, device=DEVICE))

    # B / N mismatch between quat and v_rotmat (no broadcasting).
    with pytest.raises(RuntimeError, match="same B and N"):
        quat_to_rotmat_bwd(ok_quat, torch.randn(2, 3, 3, 6, device=DEVICE))
    with pytest.raises(RuntimeError, match="same B and N"):
        quat_to_rotmat_bwd(ok_quat, torch.randn(3, 3, 3, 5, device=DEVICE))

    # Direct gsplat_c call rejects non-contiguous tensors (no implicit copy).
    nc_quat = torch.randn(2, 5, 4, device=DEVICE).transpose(1, 2)
    assert not nc_quat.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        quat_to_rotmat_fwd(nc_quat)
    with pytest.raises(RuntimeError, match="contiguous"):
        quat_to_rotmat_bwd(nc_quat, ok_v)

    nc_v = torch.randn(2, 3, 5, 3, device=DEVICE).transpose(2, 3)
    assert not nc_v.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        quat_to_rotmat_bwd(ok_quat, nc_v)
