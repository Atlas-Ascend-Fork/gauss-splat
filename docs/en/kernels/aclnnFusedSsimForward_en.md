# aclnnFusedSsimForward

[View Source Code (arch22)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/fused_ssim_forward/op_kernel/arch22/fused_ssim_forward.cpp) | [View Source Code (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/fused_ssim_forward/op_kernel/arch35/fused_ssim_forward.cpp)

## Product Support

| Product | Supported |
| :--- | :---: |
| Ascend 950PR/Ascend 950DT | Yes (arch35, this interface) |
| Atlas A3 training series products/Atlas A3 inference series products | Yes (arch22; `gauss_splat.fused_ssim` without mask) |
| Atlas A2 training series products/Atlas A2 inference series products | Yes (arch22; `gauss_splat.fused_ssim` without mask) |
| Atlas 200I/500 A2 inference products | No |
| Atlas inference series products | No |
| Atlas training series products | No |

> This document describes the interface on arch35 (A5 / Ascend950PR). The `kernels/fused_ssim_forward/op_host/arch22/` and `op_kernel/arch22/` directories keep the arch22 interface implementation for A2/A3 (`ssim_map + 5 window moments`, with a different aclnn signature). The Python layer `gauss_splat.ops.fused_ssim` dispatches by architecture: arch35 calls this interface (with `mask` support); arch22 provides the same scalar interface through the arch22 operators but does **not support `mask`** (passing `mask` raises `ValueError`) — do not pass `mask` on arch22.

## Function Description

- Interface function: `aclnnFusedSsimForward` computes the forward result of the structural similarity (SSIM) between two images. The inputs are images `x` and `y`, a 1D Gaussian window `weight`, an optional per-pixel weight `mask`, and the attribute `windowSize`. The interface outputs the weighted-mean scalar `score` of the SSIM map and four per-pixel derivative coefficient maps `v_mu1`, `v_mu2`, `v_s12`, `v_s11`. Naming: `v_mu1` is the derivative coefficient of `s` with respect to `mu1 = G(x)` (the window mean of `x`); `v_mu2` is the derivative coefficient of `s` with respect to `mu2 = G(y)` (the window mean of `y`); `v_s12` is the derivative coefficient of `s` with respect to `s12 = G(x·y)` (cross-correlation); `v_s11` is the derivative coefficient of `s` with respect to `s11 = G(x²)` (the same as `s22 = G(y²)`; the implementation carries the common factor 2, i.e. `2·∂s/∂s11 = 2·∂s/∂s22`). All four derivative maps already include the `mask` weight and the `D_safe` normalization (`v_mu1 = (M/D_safe)·∂s/∂mu1`, `v_mu2 = (M/D_safe)·∂s/∂mu2`, `v_s12 = (M/D_safe)·∂s/∂s12`, `v_s11 = (M/D_safe)·2∂s/∂s11`; without a `mask`, `M ≡ 1` and `D_safe = N = B×C×H×W`). `v_mu1`, `v_mu2`, `v_s12`, `v_s11` are reused directly by `aclnnFusedSsimBackward`, so the backward pass neither recomputes the window moments nor reads `mask` again, and no longer divides by `D`; `score` is unchanged.

- Invocation rule: used together with `aclnnFusedSsimBackward`. The forward outputs `v_mu1`, `v_mu2`, `v_s12`, `v_s11` must be passed to the backward interface unchanged, and `weight` and `windowSize` must stay consistent.

- Computation formula:

  Let $G(\cdot)$ denote the zero-padded separable Gaussian filter using the 1D window $g[t] = weight[t]$ ($t = 0,\dots,windowSize-1$, $r = windowSize // 2$): horizontal first and then vertical, computed independently on each $(b,c)$ plane.

  $$
  H_F(h, w) = \sum_{t=0}^{K-1} g[t]\,F(h,\,w+t-r),\qquad G(F)(h,w) = \sum_{t=0}^{K-1} g[t]\,H_F(h+t-r,\,w)
  $$

  where $K = windowSize$ and $F$ is 0 outside the image boundary. The five window moments are:

  $$
  u = G(x),\quad v = G(y),\quad xx = G(x \odot x),\quad yy = G(y \odot y),\quad xy = G(x \odot y)
  $$

  Here $u = \mu_1 = G(x)$, $v = \mu_2 = G(y)$, $xx = s_{11} = G(x \odot x)$, $yy = s_{22} = G(y \odot y)$, and $xy = s_{12} = G(x \odot y)$.

  With $C_1 = 10^{-4}$ and $C_2 = 9\times10^{-4}$, the per-pixel SSIM map $s$ is (the variances are not clamped, consistent with the original 3DGS implementation):

  $$
  A = 2uv + C_1,\quad B = 2(xy - uv) + C_2,\quad P = u^2 + v^2 + C_1,\quad Q = (xx - u^2) + (yy - v^2) + C_2
  $$

  $$
  s = \frac{A \cdot B}{P \cdot Q}
  $$

  Per-pixel derivative coefficients (common factor $h = 2/(P \cdot Q)$):

  $$
  v_{\mathrm{mu1}} = h\,(v(B - A) - s\,u(Q - P)),\quad v_{\mathrm{mu2}} = h\,(u(B - A) - s\,v(Q - P)),\quad v_{\mathrm{s12}} = h\,A,\quad v_{\mathrm{s11}} = -h\,s\,P
  $$

  where $v_{\mathrm{s11}}$ is the derivative coefficient of `s` with respect to $s_{11} = G(x^2)$; since $s_{22} = G(y^2)$ is symmetric to $s_{11}$ in the formula, the implementation carries the common factor 2, i.e. $2\partial s/\partial s_{11} = 2\partial s/\partial s_{22}$.

  Let $M(p)$ be the weight broadcast to $[B, C, H, W]$ (the aclnn input requires `mask` to be fixed to $[B, 1, H, W]$, shared by all channels of the same batch; without a `mask`, $M \equiv 1$. The Python interface `gauss_splat.fused_ssim` accepts `HW`/`BHW`/`B1HW` shapes and normalizes them to $[B, 1, H, W]$ before calling aclnn). The normalization factor and the outputs are:

  $$
  D = \sum_{p} M(p),\qquad D_{safe} = \begin{cases}D, & D > 0\\1, & D = 0\end{cases}
  $$

  $$
  score = \sum_{p} \frac{M(p)\,s(p)}{D_{safe}}
  $$

  $$
  v_{\mathrm{mu1},out} = \frac{M}{D_{safe}} \odot v_{\mathrm{mu1}},\quad
  v_{\mathrm{mu2},out} = \frac{M}{D_{safe}} \odot v_{\mathrm{mu2}},\quad
  v_{\mathrm{s12},out} = \frac{M}{D_{safe}} \odot v_{\mathrm{s12}},\quad
  v_{\mathrm{s11},out} = \frac{M}{D_{safe}} \odot v_{\mathrm{s11}}
  $$

  Without a `mask`, $D_{safe} = B \times C \times H \times W$. Values in `mask` that do not satisfy $0 \le v \le 3.4028234663852886 \times 10^{38}$ (negative numbers, NaN, positive or negative infinity) are set to 0 in the computation (invalid values are no longer counted). When $D = 0$, $score = 0$ and all four derivative maps are 0.

## Function Prototype

Each operator is divided into a two-stage interface. You must first call "aclnnFusedSsimForwardGetWorkspaceSize" to obtain the required workspace size and the executor that contains the operator computation process, and then call "aclnnFusedSsimForward" to execute the computation.

```cpp
aclnnStatus aclnnFusedSsimForwardGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *y,
  const aclTensor  *weight,
  const aclTensor  *mask,
  int64_t          windowSize,
  aclTensor        *score,
  aclTensor        *v_mu1,
  aclTensor        *v_mu2,
  aclTensor        *v_s12,
  aclTensor        *v_s11,
  uint64_t         *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnFusedSsimForward(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnFusedSsimForwardGetWorkspaceSize

- **Parameter Description:**

  <table style="table-layout: fixed; width: 1500px">
  <colgroup>
  <col style="width: 200px">
  <col style="width: 100px">
  <col style="width: 300px">
  <col style="width: 400px">
  <col style="width: 150px">
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Usage</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x (const aclTensor*)</td>
      <td>Input</td>
      <td>First input image, corresponding to x in the formula.</td>
      <td>Empty tensors are not supported. The shape must be the same as y. The number of elements must not exceed 2^31-1, and both image_height and image_width must not exceed 2^31-1-1024.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>y (const aclTensor*)</td>
      <td>Input</td>
      <td>Second input image, corresponding to y in the formula.</td>
      <td>Empty tensors are not supported. The shape must be the same as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>weight (const aclTensor*)</td>
      <td>Input</td>
      <td>1D Gaussian window, corresponding to g[t] in the formula, zero-padded to the fixed length 16.</td>
      <td>Empty tensors are not supported. The length is fixed to 16; the first windowSize elements participate in the computation and the remaining elements do not. The operator uses the passed coefficients as-is and does not normalize them.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1-D (16,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>mask (const aclTensor*)</td>
      <td>Input</td>
      <td>Per-pixel weight of the SSIM map, corresponding to M(p) in the formula.</td>
      <td>Optional input; a null pointer means no weight is used, in which case D = batch_size × channel_num × image_height × image_width. Empty tensors are not supported. Values must be non-negative and finite; fractional weights are allowed. Non-finite values (NaN, ±Inf) and negative values do not raise an error and are sanitized to 0 in the computation (they do not contribute to any output statistic). The aclnn input is fixed to 4-D (batch_size, 1, image_height, image_width), and batch_size, image_height and image_width must match x. The Python binding `gauss_splat.fused_ssim` still accepts (H, W)/(1, H, W), which the binding layer expands to [B,1,H,W].</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, 1, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>windowSize (int64_t)</td>
      <td>Input</td>
      <td>Effective length of the 1D Gaussian window, corresponding to K in the formula.</td>
      <td>Required attribute. An odd number in the range [1, 15].</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>score (aclTensor*)</td>
      <td>Output</td>
      <td>Weighted-mean scalar of the SSIM map, corresponding to score = Σ(M·s)/D_safe in the formula.</td>
      <td>Empty tensors are not supported.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1-D (1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_mu1 (aclTensor*)</td>
      <td>Output</td>
      <td>Per-pixel derivative coefficient map (M/D_safe)·∂s/∂mu1, where mu1 = G(x) (the window mean of x); reused by the backward pass.</td>
      <td>Empty tensors are not supported. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_mu2 (aclTensor*)</td>
      <td>Output</td>
      <td>Per-pixel derivative coefficient map (M/D_safe)·∂s/∂mu2, where mu2 = G(y) (the window mean of y); reused by the backward pass.</td>
      <td>Empty tensors are not supported. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_s12 (aclTensor*)</td>
      <td>Output</td>
      <td>Per-pixel derivative coefficient map (M/D_safe)·∂s/∂s12, where s12 = G(x·y) (cross-correlation); reused by the backward pass.</td>
      <td>Empty tensors are not supported. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_s11 (aclTensor*)</td>
      <td>Output</td>
      <td>Per-pixel derivative coefficient map (M/D_safe)·2∂s/∂s11, where s11 = G(x²) (the same as s22 = G(y²); the implementation carries the common factor 2, i.e. 2·∂s/∂s11 = 2·∂s/∂s22); reused by the backward pass.</td>
      <td>Empty tensors are not supported. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the operator executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value:**

  aclnnStatus: status code. For details, see [aclnn Return Codes](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/aclnn_return_code.md).

  The first-stage interface validates the input parameters and reports an error in the following scenarios (return codes were revised against real-NPU measurements; verified on Ascend950PR):

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Code Value</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>Any of x, y, weight, score, v_mu1, v_mu2, v_s12, v_s11 is a null pointer. mask is optional and may be a null pointer.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of any of x, y, weight, score, v_mu1, v_mu2, v_s12, v_s11 is not FLOAT, or the data format is not ND (formats such as FRACTAL_NZ that change the memory layout belong to this category). 4-D NCHW and NHWC (storage format ND) are layout-equivalent to ND and are accepted as ND without an error.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="6">561002</td>
      <td>The shapes of x, y, v_mu1, v_mu2, v_s12, v_s11 are inconsistent, or the dimension is not 4; the shape of score is not (1,).</td>
    </tr>
    <tr>
      <td>The shape of weight is not (16,).</td>
    </tr>
    <tr>
      <td>The dimension of mask is not 4, or the shape of mask is not (batch_size, 1, image_height, image_width) (where batch_size, image_height and image_width must match x, and dimension 1 must be 1).</td>
    </tr>
    <tr>
      <td>The data type of mask is not FLOAT, or the data format is not ND. mask is optional; the common layer does not validate its data type or format, and the operator tiling rejects it with 561002 (instead of 161002).</td>
    </tr>
    <tr>
      <td>windowSize is not an odd number, or is outside the range [1, 15].</td>
    </tr>
    <tr>
      <td>The number of elements in x exceeds 2^31-1; or image_height or image_width exceeds 2^31-1-1024 (int32 tile geometry margin); or any dimension of x, y, weight is 0 (empty tensors are not supported; this check is entered only when some tensors are empty).</td>
    </tr>
  </tbody>
  </table>

  The following scenario is not rejected by the first-stage interface; the second-stage interface returns an error:

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Code Value</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>Second-stage interface aclnnFusedSsimForward: when a non-contiguous ND view (such as a transposed, broadcast, or sliced view) is passed directly as an input, the first-stage interface does not validate contiguity (the tensor strides are not passed to tiling), and the second-stage interface returns 161002 (measured on real NPU). The Python/C++ binding layer converts inputs to contiguous before the call, so this error does not occur through the bindings.</td>
    </tr>
  </tbody>
  </table>

  Empty tensors: the interface does not support empty tensors. When only some tensors are empty, the first-stage interface returns 561002; when all 4-D tensors (x, y and v_mu1, v_mu2, v_s12, v_s11) are empty, the score output is still a non-empty (1,) tensor, so the first-stage interface also returns 561002 (measured on real NPU; the empty-tensor fast path is not triggered).

## aclnnFusedSsimForward

- **Parameter Description:**

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the device, obtained from the first-stage interface aclnnFusedSsimForwardGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream on which the task is executed.</td>
    </tr>
  </tbody>
  </table>

- **Return Value:**

  aclnnStatus: status code. For details, see [aclnn Return Codes](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/aclnn_return_code.md).

## Constraints

- Determinism: aclnnFusedSsimForward is deterministic by default. With the same inputs, shapes, windowSize, and mask mode, the accumulation order of each output is fixed and the results are bitwise identical.
- Batch consistency: batch-consistent by default. v_mu1, v_mu2, v_s12, and v_s11 are computed independently on (batch_size × channel_num) planes and are independent of the other samples in the batch; score is the weighted mean of the whole batch and by definition depends on all samples in the batch.
- Data types and formats: the data types of x, y, weight, mask, score, v_mu1, v_mu2, v_s12, v_s11 are all FLOAT, and the data format is ND for all of them. Other data types are not supported. 4-D NCHW and NHWC (storage format ND) are layout-equivalent to ND and are accepted as ND.
- Contiguity: all input and output tensors must be contiguous in memory; tensors with non-contiguous subscripts are not supported. Non-contiguous inputs must be converted to contiguous by the caller before the call (the Python/C++ binding layer does this automatically). When a non-contiguous ND view is passed directly through the two-stage interfaces, the first-stage interface does not validate contiguity, and the second-stage interface returns 161002 (ACLNN_ERR_PARAM_INVALID).
- Shape constraints: the shapes of x, y, v_mu1, v_mu2, v_s12, and v_s11 are identical and 4-dimensional, and each dimension is not less than 1; weight is a 1-D tensor of length 16; score is a 1-D tensor of length 1. Empty tensors are not supported: when only some tensors are empty, the first-stage interface returns 561002; when all 4-D tensors are empty, the score output is still a non-empty (1,) tensor, so the first-stage interface also returns 561002 without computation.
- mask shape and broadcast rules: the aclnn interface requires `mask` to be fixed to 4-D (batch_size, 1, image_height, image_width): all channels of the same batch share the same weight, and each batch uses its own weight. The Python interface `gauss_splat.fused_ssim` accepts `HW`/`BHW`/`B1HW` mask shapes and normalizes them to 4-D (batch_size, 1, image_height, image_width) before calling aclnn; image inputs accept `CHW`/`BCHW`, and `CHW` is normalized to `BCHW` before the call.
- mask value constraints: values must be non-negative and finite, and fractional weights are allowed. Negative numbers, NaN, and positive or negative infinity do not raise an error and are sanitized to 0 in the computation (invalid values are not counted in any output).
- Normalization constraint: v_mu1, v_mu2, v_s12, v_s11 already include the `M/D_safe` normalization; the denominator is not clamped when D is greater than 0 (`D_safe = D`); when D equals 0, `D_safe = 1`, score is 0, and v_mu1, v_mu2, v_s12, v_s11 are all 0.
- windowSize constraint: an odd number in the range [1, 15]; when used together with aclnnFusedSsimBackward, windowSize and weight of both must be identical.
- Size constraint: the number of elements in x must not exceed 2^31-1; both image_height and image_width must not exceed 2^31-1-1024 (int32 tile geometry margin); image_height and image_width do not need to be aligned and can be any positive integer (including 1).

**Dimension Variable Description:**

- batch_size: batch size, indicating the number of image batches processed at a time.
- channel_num: number of image channels.
- image_height: image height.
- image_width: image width.

## Calling Example

- C++ aclnn two-stage case: see `tests/kernels/test_fused_ssim_forward.cpp`
- Python case: see `tests/ops/test_fused_ssim.py` (public API `gauss_splat.fused_ssim`, see [gauss_splat API document](../gauss_splat_api_en.md))
