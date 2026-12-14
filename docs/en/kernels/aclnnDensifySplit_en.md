# aclnnDensifySplit

[View Source Code (arch35)](../../../kernels/densify_split/op_kernel/arch35/densify_split.cpp)

## Product Support

| Product | Supported |
| :--- | :---: |
| Ascend 950PR/Ascend 950DT | Yes |
| Atlas A3 training series products/Atlas A3 inference series products | No |
| Atlas A2 training series products/Atlas A2 inference series products | No |
| Atlas 200I/500 A2 inference products | No |

> Only the arch35 (A5) implementation is provided. `aclnnDensifySplit` is not registered on A2/A3.
> This PR only delivers the operator and its C++ registration/binding; training-side `split()` /
> `duplicate()` integration is out of scope. The kernel entry uses `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`, because the cross-core
> count reduction relies on `ALLVEC_READY/ALLVEC_WAIT`, which is unavailable under `KERNEL_TYPE_AIV_ONLY`.

## Function Description

- Purpose: a fused operator for the Adaptive Density Control (ADC) stage of 3D Gaussian Splatting.
  Based on `cloneMask` / `splitMask`, it performs mask compaction with stable ordering, clone
  duplication, ordinary split (`longAxis=0`) or long-axis split (`longAxis=1`) geometry, and
  scatters the resulting attributes directly to their final GM positions in a single launch.
- Use case: performs clone/split mask compaction, child geometry and attribute scatter in one kernel;
  training-side integration (e.g. `gauss_splat` `split()` / `duplicate()`) is implemented separately.
- Computation formulas:

Ordinary split (`longAxis=0`). For each split parent, let $q=(w,x,y,z)$ be the normalized
quaternion, $R(q)$ its rotation matrix, $s\in\mathbb{R}^3$ the activated scale, and
$\varepsilon_0,\varepsilon_1\sim\mathcal{N}(0,1)^3$ independent noise for the two children:

$$
\Delta_c = R(q)\,\big(s\odot\varepsilon_c\big),\quad
\mu_c = \mu + \Delta_c \quad(c=0,1)
$$

$$
s_c = \ln(0.625\cdot s),\qquad p_c = p
$$

where $p$ is the parent opacity logit. The output order is clone block, split child0 block, split
child1 block, each sorted by ascending source index.

Long-axis split (`longAxis=1`, explicitly enabled by the caller): pick the largest scale axis $a$ and use

$$
\delta = s\odot e_a\cdot f,\qquad f = \begin{cases}1.5,& edc=1\\0.5,& edc=0\end{cases}
$$

The two child means are $\mu+\delta$ and $\mu-\delta$; scales are shrunk according to `edc` and then
logged; the output opacity is $0.6\times$ the input `opacity`. The operator does not change the
numeric convention of `opacity` and does not apply sigmoid/logit: the ordinary split outputs the
input `opacity`, the long-axis split outputs `0.6 * opacity`, and whether the caller passes a raw
logit or an activated value is up to the caller.

Effect of `edc` on child scales:

| `edc` | Longest-axis child scale | Other two axes |
| :---: | :--- | :--- |
| 0 | `0.75 × s_max` | `0.75 × s_i` |
| 1 | `0.5 × s_max` (i.e. `(s_max/1.7)×0.85`) | `0.85 × s_i` |

The clone branch copies the parent attributes in ascending source-index order
(`means/rawScales/quats/features` are copied directly; the clone `oo` is `rawOpacity`). When one
call contains both clone and split, the clone part of `oo` remains `rawOpacity` while the split
part is the ordinary-split `opacity` or the long-axis `0.6 * opacity`; the caller must handle the
two parts accordingly.

## Function Prototype

Two-stage interface:

```Cpp
aclnnStatus aclnnDensifySplitGetWorkspaceSize(
    const aclTensor *means, const aclTensor *quats, const aclTensor *rawScales,
    const aclTensor *rawOpacity, const aclTensor *scales, const aclTensor *opacity,
    const aclTensor *dc, const aclTensor *sh, const aclTensor *featuresDo, const aclTensor *ro,
    const aclTensor *cloneMask, const aclTensor *splitMask, const aclTensor *noise,
    int64_t n, int64_t m, int64_t clones, int64_t splits,
    int64_t kdc, int64_t ksh, int64_t kdo, int64_t kro,
    int64_t fdc, int64_t fsh, int64_t fdo, int64_t fro,
    int64_t blocks, int64_t longAxis, int64_t edc, int64_t sampleCols,
    const aclTensor *omOut, const aclTensor *oqOut, const aclTensor *osOut, const aclTensor *ooOut,
    const aclTensor *odcOut, const aclTensor *oshOut, const aclTensor *odoOut, const aclTensor *oroOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);
```

```Cpp
aclnnStatus aclnnDensifySplit(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

## Parameters

### Inputs

| Name | Description | Data Type | Format | Shape |
| :--- | :--- | :--- | :--- | :--- |
| means | Parent Gaussian means | FLOAT | ND | [3, N] |
| quats | Parent Gaussian quaternions (normalized inside the kernel) | FLOAT | ND | [4, N] |
| rawScales | Raw log scales (copy source for clone) | FLOAT | ND | [3, N] |
| rawOpacity | Raw opacity logits (copy source for clone; the clone `oo` outputs this value) | FLOAT | ND | [N, 1] |
| scales | Activated scales (split geometry) | FLOAT | ND | [3, N] |
| opacity | Base opacity for split children; ordinary split copies it, long-axis scales it by 0.6; the operator does not apply sigmoid/logit | FLOAT | ND | [N, 1] |
| dc | DC features | FLOAT | ND | [kdc, 3, N] |
| sh | Higher-order SH features | FLOAT | ND | [ksh, 3, N] |
| featuresDo | Trainable features | FLOAT | ND | [kdo, 1, N] |
| ro | Read-only features | FLOAT | ND | [kro, 1, N] |
| cloneMask | Clone mask (0/1 recommended; non-zero means true) | UINT8 | ND | [N] |
| splitMask | Split mask (0/1 recommended; non-zero means true) | UINT8 | ND | [N] |
| noise | Standard-normal noise; column order is defined in Constraints | FLOAT | ND | [3, sampleCols] |

### Outputs

| Name | Description | Data Type | Format | Shape |
| :--- | :--- | :--- | :--- | :--- |
| omOut / osOut | New Gaussian means / log scales | FLOAT | ND | [3, M] |
| oqOut | New Gaussian quaternions (copied from parents) | FLOAT | ND | [4, M] |
| ooOut | New Gaussian opacity; clone part=`rawOpacity`, split part=`opacity` (long-axis: `0.6*opacity`) | FLOAT | ND | [M, 1] |
| odcOut / oshOut | New Gaussian features | FLOAT | ND | [kdc, 3, M] / [ksh, 3, M] |
| odoOut / oroOut | New Gaussian features | FLOAT | ND | [kdo, 1, M] / [kro, 1, M] |

`M = clones + 2 * splits`. The output order is fixed as clone block, split child0 block, split child1
block, each sorted by ascending source index (the same stable order as `torch.nonzero`). The output
contains only the newly added Gaussians; the caller concatenates the non-selected parents in their
original order.

### Attributes

| Attribute | Description |
| :--- | :--- |
| n / m | Number of input Gaussians N / number of appended Gaussians M |
| clones / splits | Number of clones / number of split parents |
| kdc / ksh / kdo / kro | Dimension-0 length of each feature tensor |
| fdc / fsh / fdo / fro | Flattened channel counts (`fdc=3*kdc`, `fsh=3*ksh`, `fdo=kdo`, `fro=kro`) |
| blocks | `ceil(n / 896)`, must match the kernel `BLOCK=896` |
| longAxis | 1 = long-axis split, 0 = ordinary split |
| edc | EDC scale policy for the long-axis split (only meaningful when `longAxis=1`) |
| sampleCols | Noise columns: `2 * splits` for ordinary split, 0 for long-axis split |

## Return Values

| Value | Description |
| :--- | :--- |
| `ACLNN_SUCCESS` | Success |
| `ACLNN_ERR_PARAM_NULLPTR` | Null input pointer |
| `ACLNN_ERR_PARAM_INVALID` | Invalid parameter (dtype/shape/attribute mismatch, etc.) |
| `ACLNN_ERR_INNER_INFERSHAPE_ERROR` | InferShape failure |
| `ACLNN_ERR_INNER_TILING_ERROR` | Tiling failure |

The C++ binding validates NPU/FP32/shape/counts before entering aclnn. Invalid parameters raise directly.

## Constraints

- Only FP32, ND, contiguous tensors are supported. The aclnn interface and C++ binding require
  channel-first layout (`[D,N]` / `[K,C,N]` / `[N,1]`); N-first must be converted by the caller.
- The C++ binding checks masks for NPU, UINT8, contiguity and element count `n`; it does not force
  rank `[N]` and does not validate the value range. The kernel treats any non-zero as true;
  `cloneMask` and `splitMask` should be mutually exclusive, clone takes priority on overlap, and
  overlapping input must not be relied upon. If you have a bool mask, pass
  `mask.view(torch.uint8)`; a bool tensor is rejected.
- `n` must be greater than 0; `blocks` must equal `ceil(n/896)`, so `n>0` implies `blocks>0`; `m` must equal `clones + 2*splits`.
- `clones` / `splits` must equal the number of non-zero elements in `cloneMask` / `splitMask`;
  the binding only checks `m=clones+2*splits`, not consistency with the masks.
- Zero-channel features (`k*=0`) require a non-null empty view (e.g. `sh[:0]`, `sh[:0, :1, :]`),
  not `None`.
- `noise` column order is `dim * sampleCols + child * splits + rank`, where `dim∈[0,3)`,
  `child∈{0,1}`, and `rank` is the 0-based index of the split parent in the stable split sequence.
  Ordinary split noise must be generated by the caller as standard normal.
- Long-axis split / EDC are passed explicitly through `longAxis` / `edc`; `revised_opacity` is not
  an operator parameter.
- The kernel uses cross-core collective synchronization (`ALLVEC_READY/ALLVEC_WAIT`), so it must run
  in mix mode with `blocks>0`.
- UB budget: `2*(17+10)*896*4 + 2*2*896*4 = 203 KiB`; host tiling requests 216 KiB.
- SIMT VF thread counts are configured per stage: `stage_masks`/`load_mask_geometry` 512,
  `scatter_mask_attributes` 1024, `publish_counts`/`prefix_block_counts` 128. Loops adapt with
  `GetThreadNum`, so the math is independent of the thread count.

## Call Example

The low-level binding is in `gauss_splat/csrc/DensifySplit.cpp`; training-side `split()` /
`duplicate()` integration is out of scope for this PR.

Ordinary split (`longAxis=0`):

```python
import torch
from gauss_splat import gsplat_c as C

n, splits = 2000, 396            # splits = mask.sum()
m = 2 * splits
means = torch.randn(3, n, device="npu")          # [3,N]
quats = torch.randn(4, n, device="npu")
raw_scales = torch.randn(3, n, device="npu")
raw_opacity = torch.randn(n, 1, device="npu")
scales = torch.exp(raw_scales)
sh = torch.randn(16, 3, n, device="npu")
clone_mask = torch.zeros(n, dtype=torch.uint8, device="npu")
split_mask = torch.ones(n, dtype=torch.uint8, device="npu")
noise = torch.randn((3, m), dtype=torch.float32, device="npu")
zero_c3 = sh[:0]
zero_c1 = sh[:0, :1, :]
om, oq, os, oo, odc, osh, odo, oro = C.densify_split(
    means, quats, raw_scales, raw_opacity, scales, raw_opacity,
    zero_c3, sh, zero_c1, zero_c1,
    clone_mask, split_mask, noise,
    0, splits, 0, 0,
)
```

The Python binding derives `n/m/k*/sampleCols` from tensor shapes, so callers do not pass them.

For long-axis split (`longAxis=1`), pass `noise = torch.empty((3, 0))`; the caller-provided
`opacity` is used directly as the split base and the operator does not apply sigmoid/logit. If
`raw_opacity` is passed, the split part of `oo` is `0.6 * raw_opacity`; if
`sigmoid(raw_opacity)` is passed, the output is the corresponding activated value.

## Change Log

| Version | Change |
| :--- | :--- |
| 1.0.0 | AscendC implementation generated from easyasc-3dgs `kernels/a5/gaussian/densify_split.py` / `densify_compact.py`; arch35 only. |
| 1.1.0 | Renamed the operator to `aclnnDensifySplit`; per-stage SIMT thread counts; added input validation. |
| 1.2.0 | Split counts/bases buffers and 128B-align the bases buffer; skip split geometry for clone-only; `densify_split` binding is registered only for A5. |
