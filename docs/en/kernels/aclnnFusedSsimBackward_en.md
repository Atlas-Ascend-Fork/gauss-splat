# aclnnFusedSsimBackward

[View Source Code (arch22)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/fused_ssim_backward/op_kernel/arch22/fused_ssim_backward.cpp) | [View Source Code (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/fused_ssim_backward/op_kernel/arch35/fused_ssim_backward.cpp)

## Product Support

| Product | Supported |
| :--- | :---: |
| Ascend 950PR/Ascend 950DT | Yes (arch35, this interface) |
| Atlas A3 training series products/Atlas A3 inference series products | Yes (arch22; `gauss_splat.fused_ssim` without mask) |
| Atlas A2 training series products/Atlas A2 inference series products | Yes (arch22; `gauss_splat.fused_ssim` without mask) |
| Atlas 200I/500 A2 inference products | No |
| Atlas inference series products | No |
| Atlas training series products | No |

> This document describes the interface on arch35 (A5 / Ascend950PR): the inputs are the `v_mu1/v_mu2/v_s12/v_s11` derivative coefficient maps saved by the forward pass (already normalized by `M/D_safe`) and the scalar `gradScore`, and the outputs are `dx/dy`. The `kernels/fused_ssim_backward/op_host/arch22/` and `op_kernel/arch22/` directories keep the arch22 interface implementation for A2/A3 (`grad_ssim_map + 5 window moments`, with a different aclnn signature). The Python layer `gauss_splat.ops.fused_ssim` dispatches by architecture: arch35 calls this interface (with `mask` support); arch22 passes `grad_score / N` as `grad_ssim_map` to the arch22 backward operator, exposing the same scalar interface but without **mask** support (passing `mask` raises `ValueError`).

## Function Description

- Interface function: `aclnnFusedSsimBackward` computes the gradients of the SSIM weighted-mean scalar with respect to the two input images. The interface reuses the four per-pixel derivative coefficient maps `v_mu1`, `v_mu2`, `v_s12`, `v_s11` output by `aclnnFusedSsimForward` (already normalized by `M/D_safe`), together with the images `x`, `y`, the 1D Gaussian window `weight`, the upstream scalar gradient `gradScore`, and the attribute `windowSize`, and outputs `dx` and `dy`. Naming: `v_mu1` is the derivative coefficient of `s` with respect to `mu1 = G(x)` (the window mean of `x`); `v_mu2` is the derivative coefficient of `s` with respect to `mu2 = G(y)` (the window mean of `y`); `v_s12` is the derivative coefficient of `s` with respect to `s12 = G(x·y)` (cross-correlation); `v_s11` is the derivative coefficient of `s` with respect to `s11 = G(x²)` (the same as `s22 = G(y²)`; the implementation carries the common factor 2, i.e. `2·∂s/∂s11 = 2·∂s/∂s22`). The interface does not recompute the window moments or the SSIM intermediates, does not read the `mask` used by the forward pass, and no longer divides by `D`.

- Invocation rule: used together with `aclnnFusedSsimForward`. `v_mu1`, `v_mu2`, `v_s12`, `v_s11` must be the unchanged outputs of the forward interface, and `weight` and `windowSize` must be consistent with the forward pass.

- Computation formula:

  Let $G(\cdot)$ denote the zero-padded separable Gaussian filter using the 1D window $g[t] = weight[t]$ ($t = 0,\dots,windowSize-1$, $r = windowSize // 2$). The Gaussian window is symmetric, so its adjoint (transpose) equals itself and the backward pass reuses the same coefficients:

  $$
  H_F(h, w) = \sum_{t=0}^{K-1} g[t]\,F(h,\,w+t-r),\qquad G(F)(h,w) = \sum_{t=0}^{K-1} g[t]\,H_F(h+t-r,\,w)
  $$

  where $K = windowSize$ and $F$ is 0 outside the boundary. The derivative maps saved by the forward pass already include the $M/D_{safe}$ normalization ($D_{safe} = D>0 ? D : 1$; without a `mask`, $D_{safe} = B \times C \times H \times W$). Let the upstream scalar gradient be $grad$; the image gradients are:

  $$
  dx = \bigl(G(v_{\mathrm{mu1}}) + Y \odot G(v_{\mathrm{s12}}) + X \odot G(v_{\mathrm{s11}})\bigr) \cdot grad,\qquad
  dy = \bigl(G(v_{\mathrm{mu2}}) + X \odot G(v_{\mathrm{s12}}) + Y \odot G(v_{\mathrm{s11}})\bigr) \cdot grad
  $$

  where $X$ and $Y$ take part element-wise at the output pixel positions. When $D = 0$ the derivative maps output by the forward pass are all 0, so $dx$ and $dy$ are all 0.

## Function Prototype

Each operator is divided into a two-stage interface. You must first call "aclnnFusedSsimBackwardGetWorkspaceSize" to obtain the required workspace size and the executor that contains the operator computation process, and then call "aclnnFusedSsimBackward" to execute the computation.

```cpp
aclnnStatus aclnnFusedSsimBackwardGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *y,
  const aclTensor  *weight,
  const aclTensor  *v_mu1,
  const aclTensor  *v_mu2,
  const aclTensor  *v_s12,
  const aclTensor  *v_s11,
  const aclTensor  *gradScore,
  int64_t          windowSize,
  aclTensor        *dx,
  aclTensor        *dy,
  uint64_t         *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnFusedSsimBackward(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnFusedSsimBackwardGetWorkspaceSize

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
      <td>Input image x of the forward computation, corresponding to X in the formula.</td>
      <td>Empty tensors are not supported. Must be identical to the x used in the forward computation. The shape must be the same as y. The number of elements must not exceed 2^31-1, and both image_height and image_width must not exceed 2^31-1-1024.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>y (const aclTensor*)</td>
      <td>Input</td>
      <td>Input image y of the forward computation, corresponding to Y in the formula.</td>
      <td>Empty tensors are not supported. Must be identical to the y used in the forward computation. The shape must be the same as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>weight (const aclTensor*)</td>
      <td>Input</td>
      <td>1D Gaussian window, corresponding to g[t] in the formula, zero-padded to the fixed length 16.</td>
      <td>Empty tensors are not supported. Must be identical to the weight passed in the forward computation. The length is fixed to 16; the first windowSize elements participate in the computation.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1-D (16,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_mu1 (const aclTensor*)</td>
      <td>Input</td>
      <td>Per-pixel derivative coefficient map (M/D_safe)·∂s/∂mu1 output by the forward pass, where mu1 = G(x) (the window mean of x), corresponding to v_mu1 in the formula.</td>
      <td>Empty tensors are not supported. Must be the unchanged output of aclnnFusedSsimForward. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_mu2 (const aclTensor*)</td>
      <td>Input</td>
      <td>Per-pixel derivative coefficient map (M/D_safe)·∂s/∂mu2 output by the forward pass, where mu2 = G(y) (the window mean of y), corresponding to v_mu2 in the formula.</td>
      <td>Empty tensors are not supported. Must be the unchanged output of aclnnFusedSsimForward. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_s12 (const aclTensor*)</td>
      <td>Input</td>
      <td>Per-pixel derivative coefficient map (M/D_safe)·∂s/∂s12 output by the forward pass, where s12 = G(x·y) (cross-correlation), corresponding to v_s12 in the formula.</td>
      <td>Empty tensors are not supported. Must be the unchanged output of aclnnFusedSsimForward. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_s11 (const aclTensor*)</td>
      <td>Input</td>
      <td>Per-pixel derivative coefficient map (M/D_safe)·2∂s/∂s11 output by the forward pass, where s11 = G(x²) (the same as s22 = G(y²); the implementation carries the common factor 2, i.e. 2·∂s/∂s11 = 2·∂s/∂s22), corresponding to v_s11 in the formula.</td>
      <td>Empty tensors are not supported. Must be the unchanged output of aclnnFusedSsimForward. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>gradScore (const aclTensor*)</td>
      <td>Input</td>
      <td>Upstream gradient of the SSIM weighted-mean scalar, corresponding to grad in the formula.</td>
      <td>Empty tensors are not supported. The aclnn interface requires a device-side 1-D (1,) tensor; the Python/C++ binding layer only requires numel==1, accepts any single-element shape such as 0-D or (1,1), and reshapes it to (1,) before the call.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1-D (1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>windowSize (int64_t)</td>
      <td>Input</td>
      <td>Effective length of the 1D Gaussian window, corresponding to K in the formula.</td>
      <td>Required attribute. An odd number in the range [1, 15]. Must be consistent with the forward computation.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dx (aclTensor*)</td>
      <td>Output</td>
      <td>Gradient of x, corresponding to dx in the formula.</td>
      <td>Empty tensors are not supported. Same shape as x.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4-D (batch_size, channel_num, image_height, image_width)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dy (aclTensor*)</td>
      <td>Output</td>
      <td>Gradient of y, corresponding to dy in the formula.</td>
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
      <td>Any of x, y, weight, v_mu1, v_mu2, v_s12, v_s11, gradScore, dx, dy is a null pointer. This interface has no optional inputs.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of any of x, y, weight, v_mu1, v_mu2, v_s12, v_s11, gradScore, dx, dy is not FLOAT, or the data format is not ND (formats such as FRACTAL_NZ that change the memory layout belong to this category). 4-D NCHW and NHWC (storage format ND) are layout-equivalent to ND and are accepted as ND without an error.</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="4">561002</td>
      <td>The shapes of x, y, v_mu1, v_mu2, v_s12, v_s11, dx, dy are inconsistent, or the dimension is not 4; the shape of weight is not (16,); when calling aclnn directly, gradScore is not 1-dimensional or its shape is not (1,) (a numel of 1 with the shape (1,1) or 0-D is not supported; through the Python/C++ binding layer, single-element shapes such as 0-D or (1,1) are accepted and reshaped to (1,)).</td>
    </tr>
    <tr>
      <td>windowSize is not an odd number, or is outside the range [1, 15].</td>
    </tr>
    <tr>
      <td>The number of elements in x exceeds 2^31-1; or image_height or image_width exceeds 2^31-1-1024 (int32 tile geometry margin).</td>
    </tr>
    <tr>
      <td>Any dimension of x, y, v_mu1, v_mu2, v_s12, v_s11, dx, dy is 0 (empty tensors are not supported; this check is entered only when some tensors are empty).</td>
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
      <td>Second-stage interface aclnnFusedSsimBackward: when a non-contiguous ND view (such as a transposed, broadcast, or sliced view) is passed directly as an input, the first-stage interface does not validate contiguity (the tensor strides are not passed to tiling), and the second-stage interface returns 161002 (ACLNN_ERR_PARAM_INVALID, measured on real NPU). The Python/C++ binding layer converts inputs to contiguous before the call, so this error does not occur through the bindings.</td>
    </tr>
  </tbody>
  </table>

  The following scenario returns success directly without tiling validation or computation: when all 4-D tensors (x, y, v_mu1, v_mu2, v_s12, v_s11, dx, dy) are empty tensors (any dimension is 0), the interface returns directly through the empty-tensor fast path.

## aclnnFusedSsimBackward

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
      <td>Workspace size allocated on the device, obtained from the first-stage interface aclnnFusedSsimBackwardGetWorkspaceSize.</td>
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

- Determinism: aclnnFusedSsimBackward is deterministic by default. Each output pixel is computed independently without cross-core accumulation, and the results are bitwise identical for identical inputs.
- Batch consistency: batch-consistent by default. dx and dy are computed independently on (batch_size × channel_num) planes and are independent of the other samples in the batch.
- Data types and formats: the data types of x, y, weight, v_mu1, v_mu2, v_s12, v_s11, gradScore, dx, and dy are all FLOAT, and the data format is ND for all of them. Other data types are not supported. 4-D NCHW and NHWC (storage format ND) are layout-equivalent to ND and are accepted as ND.
- Contiguity: all input and output tensors must be contiguous in memory; tensors with non-contiguous subscripts are not supported. Non-contiguous inputs must be converted to contiguous by the caller before the call (the Python/C++ binding layer does this automatically). When a non-contiguous ND view is passed directly through the two-stage interfaces, the first-stage interface does not validate contiguity, and the second-stage interface returns 161002 (ACLNN_ERR_PARAM_INVALID).
- Shape constraints: the shapes of x, y, v_mu1, v_mu2, v_s12, v_s11, dx, and dy are identical and 4-dimensional, and each dimension is not less than 1; weight is a 1-D tensor of length 16; when calling aclnn directly, gradScore is a 1-D tensor whose shape is strictly (1,) (a shape of (1,1) or 0-D returns 561002); through the Python/C++ binding layer, the entry only requires numel==1 and accepts single-element shapes such as 0-D or (1,1), reshaping them to (1,) before the call (the 0-D grad_out passed by autograd follows this path). Empty tensors are not supported: when only some tensors are empty, the first-stage interface returns 561002; when all 4-D tensors are empty, the interface returns success directly through the empty-tensor fast path without computation.
- Pairing constraints: v_mu1, v_mu2, v_s12, v_s11 must be the unchanged outputs of aclnnFusedSsimForward and must not be modified; weight and windowSize must be consistent with the forward computation. The interface cannot detect this consistency, and the result is undefined when they are inconsistent.
- Normalization constraint: v_mu1, v_mu2, v_s12, v_s11 already include the `M/D_safe` normalization applied by the forward pass; the backward pass no longer divides by D and scales directly by `gradScore`. When D equals 0 the forward derivative maps are all 0, so dx and dy are all 0 in this case. Negative and non-finite (NaN, ±Inf) values in the forward `mask` do not raise an error and are sanitized to 0; the backward pass does not read `mask`.
- windowSize constraint: an odd number in the range [1, 15].
- Size constraint: the number of elements in x must not exceed 2^31-1; both image_height and image_width must not exceed 2^31-1-1024 (int32 tile geometry margin); image_height and image_width do not need to be aligned and can be any positive integer (including 1).

**Dimension Variable Description:**

- batch_size: batch size, indicating the number of image batches processed at a time.
- channel_num: number of image channels.
- image_height: image height.
- image_width: image width.

## Calling Example

- C++ aclnn two-stage case: see `tests/kernels/test_fused_ssim_backward.cpp`
- Python case: see `tests/ops/test_fused_ssim_backward.py` (public API `gauss_splat.fused_ssim`, see [gauss_splat API document](../gauss_splat_api_en.md))
