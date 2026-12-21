# aclnnDensifySplit

[View Source Code (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/densify_split/op_kernel/arch35/densify_split.cpp)

## Product Support

| Product                                                     | Supported |
| :------------------------------------------------------- | :------: |
| Ascend 950PR/Ascend 950DT                   |    Yes    |
| Atlas A3 training series products/Atlas A3 inference series products |    No    |
| Atlas A2 training series products/Atlas A2 inference series products |    No    |
| Atlas 200I/500 A2 inference products                  |    No    |
| Atlas inference series products                          |    No    |
| Atlas training series products                          |    No    |

## Function Description

- Interface function: `densify_split` is a fused operator for the Adaptive Density Control (ADC) stage of 3D Gaussian Splatting. Based on `cloneMask` / `splitMask`, it performs mask compaction with stable ordering, clone duplication, ordinary split (`longAxis=0`) or long-axis split (`longAxis=1`) child geometry computation, and scatters the resulting attributes directly to their final GM positions in a single launch.
- Use case: performs clone/split mask compaction, child geometry computation, and attribute scatter in one kernel; training-side integration (e.g. `split()` / `duplicate()`) is implemented by the caller.
- Computation formula:

Ordinary split (`longAxis=0`). For each split parent, let $q=(w,x,y,z)$ be the normalized quaternion, $R(q)$ its rotation matrix, $s\in\mathbb{R}^3$ the activated scale, and $\varepsilon_0,\varepsilon_1\sim\mathcal{N}(0,1)^3$ independent noise for the two children:

$$
\Delta_c = R(q)\,\big(s\odot\varepsilon_c\big),\quad
\mu_c = \mu + \Delta_c \quad(c=0,1)
$$

$$
s_c = \ln(0.625\cdot s),\qquad p_c = p
$$

where $p$ is the parent raw opacity logit. The output order is clone segment, child0 segment, child1 segment, with source indices in ascending order within each segment.

Long-axis split (`longAxis=1`) takes the maximum component axis $a$ of $s$ and defines:

$$
\delta = s\odot e_a\cdot f,\qquad f = \begin{cases}1.5,& edc=1\\0.5,& edc=0\end{cases}
$$

The two children have means $\mu+\delta$ and $\mu-\delta$; scales are scaled according to the `edc` rule and then converted to log space; opacity is output as $0.6$ times the input `opacity`. The operator does not change the numerical convention of `opacity` and performs no sigmoid/logit conversion: ordinary split outputs the input `opacity` directly, and long-axis split outputs `0.6 * opacity`; whether the caller passes raw logits or activated values is up to the caller.

Effect of `edc` on child scales:

| `edc` | Longest-axis child scale | Other two-axis child scales |
| :---: | :--- | :--- |
| 0 | `0.75 × s_max` | `0.75 × s_i` |
| 1 | `0.5 × s_max` (that is `(s_max/1.7)×0.85`) | `0.85 × s_i` |

The clone branch stably copies parent attributes in ascending source-index order (direct copy of `means/rawScales/quats/features`; `ooOut` for clone is `rawOpacity`). When a single call contains both clone and split, the clone part of `ooOut` keeps `rawOpacity`, while the split part is the ordinary-split `opacity` or the long-axis `0.6 * opacity`; the caller must handle each segment accordingly.

## Function Prototype

Each operator is divided into a two-stage interface. You must first call the "aclnnDensifySplitGetWorkspaceSize" interface to obtain the required workspace size and the executor that contains the operator computation process, and then call the "aclnnDensifySplit" interface to execute the computation.

```Cpp
aclnnStatus aclnnDensifySplitGetWorkspaceSize(
    const aclTensor *means,
    const aclTensor *quats,
    const aclTensor *rawScales,
    const aclTensor *rawOpacity,
    const aclTensor *scales,
    const aclTensor *opacity,
    const aclTensor *dc,
    const aclTensor *sh,
    const aclTensor *featuresDo,
    const aclTensor *ro,
    const aclTensor *cloneMask,
    const aclTensor *splitMask,
    const aclTensor *noise,
    int64_t          n,
    int64_t          m,
    int64_t          clones,
    int64_t          splits,
    int64_t          kdc,
    int64_t          ksh,
    int64_t          kdo,
    int64_t          kro,
    int64_t          fdc,
    int64_t          fsh,
    int64_t          fdo,
    int64_t          fro,
    int64_t          blocks,
    int64_t          longAxis,
    int64_t          edc,
    int64_t          sampleCols,
    const aclTensor *omOut,
    const aclTensor *oqOut,
    const aclTensor *osOut,
    const aclTensor *ooOut,
    const aclTensor *odcOut,
    const aclTensor *oshOut,
    const aclTensor *odoOut,
    const aclTensor *oroOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnDensifySplit(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    const aclrtStream stream)
```

## aclnnDensifySplitGetWorkspaceSize

- **Parameter Description:**

  <table style="width: 100%">
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Usage Notes</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>means</td>
      <td>Input</td>
      <td>Parent Gaussian means.</td>
      <td>Empty tensors are not supported. All tensors use the channel-first layout.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>quats</td>
      <td>Input</td>
      <td>Parent Gaussian quaternions, normalized inside the kernel.</td>
      <td>Empty tensors are not supported.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(4, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>rawScales</td>
      <td>Input</td>
      <td>Raw log scales, used for direct clone copy.</td>
      <td>Empty tensors are not supported.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>rawOpacity</td>
      <td>Input</td>
      <td>Raw opacity logits, used for direct clone copy.</td>
      <td>Empty tensors are not supported. The clone part of ooOut outputs this value.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(N, 1)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>scales</td>
      <td>Input</td>
      <td>Activated scales, used for split geometry.</td>
      <td>Empty tensors are not supported.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>opacity</td>
      <td>Input</td>
      <td>Base opacity of split children.</td>
      <td>Empty tensors are not supported. Ordinary split outputs it unchanged; long-axis split outputs ×0.6. The operator performs no sigmoid/logit.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(N, 1)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dc</td>
      <td>Input</td>
      <td>Degree-0 features.</td>
      <td>When kdc=0, pass an empty-view rank-3 tensor of shape (0, 3, N) (for example sh[:0]); None is not accepted.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kdc, 3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sh</td>
      <td>Input</td>
      <td>Higher-order spherical harmonics features.</td>
      <td>When ksh=0, pass an empty-view rank-3 tensor of shape (0, 3, N); None is not accepted.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(ksh, 3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>featuresDo</td>
      <td>Input</td>
      <td>Trainable features.</td>
      <td>When kdo=0, pass an empty-view rank-3 tensor of shape (0, 1, N) (for example sh[:0, :1, :]); None is not accepted.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kdo, 1, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>ro</td>
      <td>Input</td>
      <td>Read-only features.</td>
      <td>When kro=0, pass an empty-view rank-3 tensor of shape (0, 1, N); None is not accepted.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kro, 1, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cloneMask</td>
      <td>Input</td>
      <td>Clone mask.</td>
      <td>Non-zero values are treated as true; 0/1 values mutually exclusive with splitMask are recommended. For a bool mask, convert it to UINT8 first with mask.view(torch.uint8).</td>
      <td>UINT8</td>
      <td>ND</td>
      <td>(N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>splitMask</td>
      <td>Input</td>
      <td>Split mask.</td>
      <td>Same as cloneMask; if it overlaps cloneMask, the clone branch takes precedence, and overlapping inputs should not be relied upon.</td>
      <td>UINT8</td>
      <td>ND</td>
      <td>(N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>noise</td>
      <td>Input</td>
      <td>Standard normal noise.</td>
      <td>Column order is dim * sampleCols + child * splits + rank; ordinary split uses (3, 2*splits) generated by the caller from a standard normal distribution, and long-axis split uses (3, 0).</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, sampleCols)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>n</td>
      <td>Input</td>
      <td>Number of input Gaussians N.</td>
      <td>Positive integer.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>m</td>
      <td>Input</td>
      <td>Number of output new Gaussians M.</td>
      <td>Must equal clones + 2 * splits.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clones</td>
      <td>Input</td>
      <td>Number of cloned parents.</td>
      <td>Must equal the number of non-zero elements in cloneMask.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>splits</td>
      <td>Input</td>
      <td>Number of split parents.</td>
      <td>Must equal the number of non-zero elements in splitMask.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kdc</td>
      <td>Input</td>
      <td>Size of dimension 0 of dc.</td>
      <td>Non-negative integer.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ksh</td>
      <td>Input</td>
      <td>Size of dimension 0 of sh.</td>
      <td>Non-negative integer.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kdo</td>
      <td>Input</td>
      <td>Size of dimension 0 of featuresDo.</td>
      <td>Non-negative integer.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kro</td>
      <td>Input</td>
      <td>Size of dimension 0 of ro.</td>
      <td>Non-negative integer.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fdc</td>
      <td>Input</td>
      <td>Flattened channel count of dc.</td>
      <td>Must equal 3 * kdc.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fsh</td>
      <td>Input</td>
      <td>Flattened channel count of sh.</td>
      <td>Must equal 3 * ksh.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fdo</td>
      <td>Input</td>
      <td>Flattened channel count of featuresDo.</td>
      <td>Must equal kdo.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fro</td>
      <td>Input</td>
      <td>Flattened channel count of ro.</td>
      <td>Must equal kro.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blocks</td>
      <td>Input</td>
      <td>Number of blocks.</td>
      <td>Must equal ceil(N / 896).</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>longAxis</td>
      <td>Input</td>
      <td>Split mode.</td>
      <td>0=ordinary split, 1=long-axis split.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>edc</td>
      <td>Input</td>
      <td>EDC scale strategy switch for long-axis split.</td>
      <td>0=disabled, 1=enabled; effective only when longAxis=1.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sampleCols</td>
      <td>Input</td>
      <td>Number of noise columns.</td>
      <td>Must be 2 * splits for ordinary split and 0 for long-axis split.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>omOut</td>
      <td>Output</td>
      <td>Means of new Gaussians.</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>oqOut</td>
      <td>Output</td>
      <td>Quaternions of new Gaussians, copied from the parent.</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(4, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>osOut</td>
      <td>Output</td>
      <td>Log scales of new Gaussians.</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>ooOut</td>
      <td>Output</td>
      <td>Opacities of new Gaussians.</td>
      <td>The clone part is rawOpacity; the split part is opacity (0.6 * opacity for long-axis split).</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(M, 1)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>odcOut</td>
      <td>Output</td>
      <td>Degree-0 features of new Gaussians.</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kdc, 3, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>oshOut</td>
      <td>Output</td>
      <td>Higher-order SH features of new Gaussians.</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(ksh, 3, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>odoOut</td>
      <td>Output</td>
      <td>Trainable features of new Gaussians.</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kdo, 1, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>oroOut</td>
      <td>Output</td>
      <td>Read-only features of new Gaussians.</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kro, 1, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size to allocate on the device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor containing the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>
- **Return Value:**

  aclnnStatus: Returns a status code. For details, refer to [aclnn Return Codes](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/aclnn_return_code.md).

  The first-stage interface completes input parameter validation and reports errors in the following scenarios:

  <table style="width: 100%">
        <thead>
            <th>Return Value</th>
            <th>Error Code</th>
            <th>Description</th>
        </thead>
        <tbody>
            <tr>
                <td>ACLNN_ERR_PARAM_NULLPTR</td>
                <td>161001</td>
                <td>Returns 161001 if a required input, output, or required attribute parameter is a null pointer.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>The data type, data format, or shape of the input/output tensor is not within the supported range, or the parameter value/attribute value is invalid.</td>
            </tr>
        </tbody>
    </table>

## aclnnDensifySplit

- **Parameter Description:**

  <table style="width: 100%">
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the device side, obtained by the first-stage interface aclnnDensifySplitGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>
- **Return Value:**

  aclnnStatus: Returns a status code. For details, refer to [aclnn Return Codes](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/aclnn_return_code.md).

## Constraints

- Only the arch35 (A5 / Ascend 950PR, Ascend 950DT) implementation is provided, and `aclnnDensifySplit` is not registered on A2/A3. Only FLOAT/UINT8, ND, contiguous tensors are supported; the interface uses the channel-first layout (`[D, N]` / `[K, C, N]` / `[N, 1]`), and N-first inputs must be converted by the caller.
- The shapes of `means`, `quats`, `rawScales`, `rawOpacity`, `scales`, `opacity`, `cloneMask`, `splitMask`, `noise`, `dc`, `sh`, `featuresDo`, and `ro` must match the table above; `M = clones + 2 * splits`, `blocks = ceil(N / 896)`, and `N > 0`, `blocks > 0`.
- `clones` / `splits` must equal the number of non-zero elements in `cloneMask` / `splitMask` respectively; the operator only checks `m = clones + 2 * splits` and does not verify these counts against the masks, so the caller must ensure consistency.
- `cloneMask` / `splitMask` must be UINT8, contiguous, and contain `N` elements; the kernel treats non-zero values as true and does not validate the value range. `cloneMask` and `splitMask` should be mutually exclusive; if they overlap, the clone branch takes precedence. If a bool mask is available, convert it with `mask.view(torch.uint8)` before passing it in.
- Zero-channel features (`kdc/ksh/kdo/kro = 0`) must be passed as empty-shape tensor views with the required rank (for example `sh[:0]`, `sh[:0, :1, :]`); `None` is not accepted.
- The `noise` column order is `dim * sampleCols + child * splits + rank`, where `dim∈[0,3)`, `child∈{0,1}`, and `rank` is the 0-based index of the split parent in the stable split sequence. Ordinary split noise must be generated by the caller from a standard normal distribution; long-axis split passes `(3, 0)`.
- Long-axis split / EDC are passed explicitly through `longAxis` / `edc`; `revised_opacity` is not an operator parameter. The numerical convention of `opacity` is decided by the caller, and the operator performs no sigmoid/logit.
- The Python binding of `densify_split` derives `n/m/k*/sampleCols` from tensor shapes and performs NPU/FP32/shape/count validation internally; callers only pass tensors and `clones/splits/longAxis/edc`. Invalid arguments are rejected directly by the C++ binding.
- The kernel entry uses `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`, and the cross-core count reduction uses `SyncAll<true>()` (host sets the `BATCH_MODE_SCHEDULE` schedule mode). `blockDim` is `min(AIV core count, blocks)`, and each AIV processes a contiguous balanced range of `blocks`; SIMT writes to `counts`/`bases` are followed by `asc_threadfence()`, and before cross-core reads a dedicated 1-thread SIMT VF invalidates the required 128B lines in the local SIMT DCache via `asc_dcci_single`, followed by normal cached reads.
- UB budget: `2*(17+10)*896*4 + 2*2*896*4 = 203 KiB`; host tiling requests 216 KiB. SIMT VF thread counts are configured per stage: `stage_masks`/`load_mask_geometry` 512, `scatter_mask_attributes` 1024, `publish_counts`/`prefix_block_counts` 128. Loops adapt with `GetThreadNum`, so the math is independent of the thread count.
- The output order is fixed as `clone segment → split child0 segment → split child1 segment`, with ascending source indices within each segment (matching the stable order of `torch.nonzero`); outputs contain only new Gaussians, and the caller concatenates unselected parents in their original order.

**Dimension Variable Description:**

- N: Number of input Gaussians.
- M: Number of output new Gaussians, equal to clones + 2 * splits.
- clones: Number of cloned parents.
- splits: Number of split parents.
- kdc / ksh / kdo / kro: Size of dimension 0 of each feature tensor.
- sampleCols: Number of noise columns, equal to 2 * splits for ordinary split and 0 for long-axis split.
- blocks: Number of blocks, equal to ceil(N / 896); the kernel BLOCK is fixed at 896.

## Calling Example

See tests/ops/test_densify_split.py
