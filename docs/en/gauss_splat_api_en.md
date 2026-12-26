# Gauss Splat API Documentation

## Overview

`gauss_splat` is a Gaussian Splatting rendering library based on Huawei Ascend NPU. It provides a complete 3D Gaussian rendering pipeline, including core operations such as projection, sorting, and rendering, and supports differentiable rendering.

## External Interface List

The following lists the current repository's `gauss_splat` Python API, shared by the `arch22` and `arch35` 3DGS paths.

### 1. Rasterizer Class

**Function**: Gaussian Splatting rasterizer, providing the complete rendering pipeline.

**Location**: `gauss_splat.Rasterizer`

This high-level API sets `vi` and `sigma` to 1 internally. `rasterization()` does not accept custom values, and its returned `info` does not contain `vi_culling`. Use the projection function below when these values are needed.

#### Main Methods

##### `rasterization()`

Renders 3D Gaussian point clouds to 2D images.

**Parameters**:

- `cam` (Tuple): Camera parameter tuple
  - `camtoworlds` (Tensor): Camera-to-world transformation matrix, shape (C, 4, 4)
  - `Ks` (Tensor): Camera intrinsic matrix, shape (C, 3, 3)
  - `render_mode` (str): Mode label, accepted values: "RGB", "D", "ED", "RGB+D", "RGB+ED"; the current implementation validates this label without selecting a different rendering path or return value; see [Render Mode](#render-mode)
- `size` (Tuple): Image size (width, height)
- `tile_size` (int): Tile size, default is 32
- `active_sh_degree` (int): Active spherical harmonics degree
- `splats` (dict): Gaussian point cloud dictionary. The shapes below are **channel-first** (`is_channel_first=True`); with the default N-first layout they are `(N, 3)`, `(N, 4)`, `(N, 3)`, `(N,)`, `(N, K, 3)` respectively. Containing:
  - `is_channel_first` (bool, optional): parameter layout switch. `True` means channel-first, `False` (default) means N-first; **pass it explicitly** to avoid layout ambiguity. For better performance, external callers are advised to convert their data to channel-first themselves and pass `True`, avoiding the in-operator layout conversion on every call
  - `means` (Tensor): Gaussian center positions, shape (3, N)
  - `quats` (Tensor): Quaternions for rotation, shape (4, N)
  - `scales` (Tensor): Scale parameters (log space), shape (3, N)
  - `opacities` (Tensor): Opacities (logits), shape (N,)
  - `sh` (Tensor): Combined spherical harmonic coefficients, shape (K, 3, N), where K is at least (active_sh_degree + 1)²
  - `bg_color` (Tensor/tuple/list, optional): background RGB for A5 `clip_lastids`, shape (3,); None disables it; passing it enables background blending; the Tensor may have `requires_grad`.
  - `alpha_max_enable` (bool, optional): whether to preallocate and expose the per-Gaussian max `α·T` densification signal on A5 `clip_lastids`; default False. This switch is fixed at initialization time and cannot be changed at runtime.
  - `grad_abs_enable` (bool, optional): whether to preallocate and expose the absolute-gradient densification signal on A5 `clip_lastids`; default False. This switch is fixed at initialization time and cannot be changed at runtime.
  - `camera_grad_enable` (bool, optional): whether to enable camera pose (extrinsics / intrinsics) gradient outputs; default False. **Uniformly controls all camera pose gradient paths**: when True, A5 preallocates `v_viewmats`/`v_ks` in `RastCtx`, sets `support_features` bit4, and returns projection-path gradients for `viewmats`/`Ks`, while the SH direction path (`sh_preprocess`) also returns the translation-component gradient of `camtoworlds`; when False, neither path produces camera gradients (even if `requires_grad` is set on `camtoworlds`/`viewmats`/`Ks`). Fixed at initialization time; cannot be changed at runtime.
- `camera_model` (str): Camera model, optional values: "pinhole", "ortho", "fisheye", default is "pinhole"

**Return Values**:

- `render_colors` (Tensor): Rendered color image, shape (C, H, W, 3)
- `render_depth` (Tensor): Rendered depth image, shape (C, H, W, 1)
- `info` (dict): Metadata dictionary, containing:
  - `gaussian_ids`: Original Gaussian IDs for a single A5 view, shape (cnt,); None on other paths
  - `means2d`: 2D projection coordinates, shape (B, C, 2, N)
  - `radii`: Projection radii, shape (B, C, 2, N)
  - `width`: Image width
  - `height`: Image height
  - `n_cameras`: Number of cameras

**Example**:

```python
rasterizer = gauss_splat.Rasterizer()
render_colors, render_depth, info = rasterizer.rasterization(
    cam=(camtoworlds, Ks, "RGB"),
    size=(width, height),
    tile_size=32,
    active_sh_degree=3,
    splats=splats_dict,
    camera_model="pinhole"
)
```

> **Usage limitation for the `alpha_max_enable`/`grad_abs_enable` densification signals: multi-image overlap is not supported.** When these two signals are enabled, the current implementation only supports "one forward → one backward → next image". Do not forward multiple images on the same `Rasterizer` and then run a single/combined backward (including gradient accumulation, multi-loss merging, or checkpoint recompute that keep multiple autograd graphs alive). The `alpha_max`/`grad_abs` signal buffers in `RastCtx` are reused across graphs; retaining `info`/signal outputs also pins autograd nodes and memory. For multi-image accumulation, each graph needs its own `RastCtx`/signal buffers (not provided yet), or process images one by one with forward→backward completed before the next image. When these two signals are disabled, this limitation does not involve these two buffers.

> **Camera pose gradients (`camera_grad_enable`) usage:** `camera_grad_enable` uniformly controls all camera pose gradients. When enabled, A5 (arch35) enables projection-backward camera-gradient outputs (`v_viewmats`/`v_ks` buffers and `support_features` bit4, with pose gradients flowing back through differentiable `torch.inverse`), and the SH direction path (`sh_preprocess`) returns the translation-component gradient of `camtoworlds` on all architectures. Enabling requires `splats["camera_grad_enable"]=True` and `requires_grad` on the camera inputs that need gradients. When disabled, neither path returns camera gradients, even if `requires_grad` is set. `v_viewmats`/`v_ks` are `RastCtx` preallocated buffers accumulated with `AtomicAdd` in backward and zeroed by `RastCtx` before each backward. Atlas A2/A3 does not support projection camera gradients (`v_viewmats`/`v_ks` stay 0); when enabled, only the SH path translation gradient of `camtoworlds` flows back (`Ks` gets no gradient on this path). The multi-image limitation is the same as above: run one image's forward→backward before the next.

---

### 2. projection_three_dims_gaussian_fused

**Function**: 3D Gaussian projection fused operation, projects 3D Gaussians onto the 2D plane and performs clipping.

**Location**: `gauss_splat.projection_three_dims_gaussian_fused`

**Parameters**:

- `means` (Tensor): Gaussian center positions, shape (B, N, 3)
- `colors` (Tensor): Color values, shape (B, 3, N)
- `covars` (Tensor, optional): Covariance matrix, shape (B, N, 3, 3). Mutually exclusive with quat/scales
- `quat` (Tensor, optional): Quaternions for rotation, shape (B, N, 4). Mutually exclusive with covars
- `scales` (Tensor, optional): Scale parameters, shape (B, N, 3). Used together with quat
- `opacities` (Tensor): Opacities, shape (B, N)
- `viewmats` (Tensor): View transformation matrix, shape (B, C, 4, 4)
- `ks` (Tensor): Camera intrinsic matrix, shape (B, C, 3, 3)
- `vi` (Tensor): Visibility weights, shape (B, C, N)
- `sigma` (Tensor): Filtering scale, shape (1,)
- `rast_ctx` (RastCtx, optional): Rasterization context; created automatically by default. On A5, projection-backward camera pose gradients require calling `prealloc_if_need` with `OutputConfig(camera_grad_enable=True)` first to preallocate `v_viewmats`/`v_ks`; backward then sets `support_features` bit4 (this gate only controls projection-backward camera-gradient outputs; setting `requires_grad` alone does NOT enable them; the SH path `camtoworlds` translation-gradient flow is uniformly controlled by `splats["camera_grad_enable"]` in `rasterization`)
- `width` (int): Image width
- `height` (int): Image height
- `eps` (float): Regularization term added to both diagonal entries of the projected 2D covariance matrix, default 0.3; this is not a minimum Gaussian radius culling threshold
- `near_plane` (float): Near plane distance, default 0.01
- `far_plane` (float): Far plane distance, default 1e10
- `calc_compensations` (bool): Whether to calculate compensation factors, default False
- `camera_model` (str): Camera model, default "pinhole"

**Return Values**:

- `means2d` (Tensor): 2D projection coordinates, shape (B, C, 2, N)
- `depths` (Tensor): Depth values, shape (B, C, N)
- `conics` (Tensor): 2D covariance inverse matrix (conic parameters), shape (B, C, 3, N)
- `opacities` (Tensor): Filtered opacities, shape (B, C, N)
- `radius` (Tensor): Projection radii, shape (B, C, 2, N)
- `covars2d` (Tensor): 2D covariance matrices, shape (B, C, 3, N)
- `colors` (Tensor): Filtered colors, shape (B, C, 3, N)
- `cnt` (Tensor): Number of valid Gaussian points, shape (B, C)
- `proj_filter` (Tensor): Projection visibility filter, shape (B, C, ceil(N/8)) on A2/A3
- `vi_culling` (Tensor): Visibility values after filtering, shape (B, C, N)

> **Projection camera pose gradients**: only when `rast_ctx` has preallocated `v_viewmats`/`v_ks` via `OutputConfig(camera_grad_enable=True)` does projection backward return gradients for `viewmats`/`ks` (`support_features` bit4). This switch only controls projection-backward outputs; setting `requires_grad` on the inputs alone does NOT enable them. The SH direction path `sh_preprocess` translation gradient of `camtoworlds` is uniformly controlled by `splats["camera_grad_enable"]` in `rasterization` (available on all architectures; no gradient is returned when disabled). Projection camera gradients are supported on A5 (arch35) only.

**Example**:

```python
means2d, depths, conics, opacities, radius, covars2d, colors, cnt, proj_filter, vi_culling = \
    gauss_splat.projection_three_dims_gaussian_fused(
        means, colors, None, quats, scales, opacities,
        viewmats, Ks, vi, sigma, None, 1920, 1080
    )
```

---

### 3. calc_render

**Function**: Calculates Gaussian Splatting rendering, performing alpha blending and depth computation. The A5 `clip_lastids` backend also returns a per-pixel `alpha`.

**Location**: `gauss_splat.calc_render`

This function processes one camera in one batch at a time. `N` is the number of Gaussian slots for that view. Each Gaussian has one value for each conic component and for opacity, so these four inputs have shape `(N,)`, rather than the projection function's `(B, C, N)`. Select the batch and camera before calling it.

**Parameters**:

- `means` (Tensor): 2D Gaussian center coordinates, shape (2, N)
- `conic0s` (Tensor): Covariance inverse matrix element 0, shape (N,)
- `conic1s` (Tensor): Covariance inverse matrix element 1, shape (N,)
- `conic2s` (Tensor): Covariance inverse matrix element 2, shape (N,)
- `opacities` (Tensor): Opacities, shape (N,)
- `colors` (Tensor): Colors, shape (3, N)
- `depths` (Tensor, optional): Depth values, shape (1, N). If None, depth is not rendered
- `tile_coords` (Tensor): Tile coordinates, shape (tileNum, 2, nPixel)
- `offsets` (Tensor): Offsets, shape(vectorCnt + (TileNum * 2))
- `sorted_gs_ids` (Tensor): Sorted Gaussian point IDs, shape (totalGauss)
- `bg_color` (Tensor, optional): background RGB, shape (3,), float32; None disables it. `calc_render` only supports the A5 `clip_lastids` backend. Passing `bg_color` enables background blending. It must be on the same device as the inputs. If it has `requires_grad=True`, backward returns `dL/dbg = Σ T_K·v_color`; whether to optimize it is managed by the caller.
- `rast_ctx` (RastCtx, optional): rasterization context, created automatically by default. On A5 `clip_lastids`, `alpha_max`/`grad_abs` are not returned by the function; they are written into `rast_ctx`:
  - First tell it which signals you want with `prealloc_if_need(..., OutputConfig(alpha_max_enable=..., grad_abs_enable=...))`: pass `alpha_max_enable=True` for `alpha_max`, `grad_abs_enable=True` for `grad_abs`, and `False` to skip.
  - Backward writes only the buffers you asked for; skipped ones stay `None` and are not computed.
  - Before writing, `CalcRender.backward` clears the buffers for you.
  - Prefer turning both on or both off. If only one is on, `info` only has that one, and projection's signal remap needs both, so it will not run.
  - If you bypass `calc_render` and call the low-level aclnn operator directly, clear the buffers yourself and pass `support_features` yourself.
  - `calc_render` only supports the A5 `clip_lastids` backend; other backends raise an error.

> On A5 `clip_lastids`, the forward pass requires `nPixel=1024` (third dim of `tile_coords`).

**Return Values** (3-tuple): `color, depth, alpha = calc_render(...)`

- `color` (Tensor): rendered color, shape (3, tileNum, nPixel)
- `depth` (Tensor | None): rendered depth, shape (1, tileNum, nPixel); `None` when `depths` is not provided
- `alpha` (Tensor | None): per-pixel `alpha = 1 - T_K`, shape (tileNum, nPixel); `None` for `clip_gsids` (A2/A3)

> With A5 `clip_lastids`, alpha is returned by the same forward pass as the color, and backward can receive `∂L/∂alpha` (via the optional `vAlpha` input underneath); `clip_gsids` has no alpha.
> Empty tiles have `alpha == 0` (`T_K = 1`). `Rasterizer.rasterize` still returns `(colors, depths, alphas, meta)`.

> The densification signals are not return values; they are written into the `rast_ctx` buffers: `alpha_max` is the maximum blending weight `max(α·T)` over covered pixels, and `grad_abs` is `(Σ|∂L/∂μ_x|, Σ|∂L/∂μ_y|)`, organized as `[B,C,N]`/`[B,C,2,N]` for strategies such as `DensifyLongAxisSplitStrategy`.
>
> The `support_features` mask of the low-level `aclnnCalcRenderBwdClipLastids` operator (`1 << 2`=alphaMax, `1 << 3`=gradAbs) is set automatically by the gauss_splat C++ wrapper (csrc) based on whether `alphaMax`/`gradAbs` are passed; `calc_render` callers do not pass the mask separately. Whether a signal is enabled is decided by `alpha_max_enable`/`grad_abs_enable` at initialization time and cannot be changed at runtime.
>
> **Multi-image limitation**: when the densification signals are enabled, `rast_ctx.alpha_max/grad_abs` are preallocated buffers reused across graphs. Do not forward multiple images and then run a combined backward on the same `RastCtx`; the later forward/backward overwrites the previous signals, causing `info` crosstalk and potentially a `modified by an inplace operation` version error. Process one image with forward→backward completed before the next, or give each graph its own `RastCtx`/signal buffers (not provided yet).

**Example**:

```python
b, c = 0, 0  # pix_coords, lb_sched and sorted_gs_id must match this view
render_colors, render_depths, render_alpha = gauss_splat.calc_render(
    means2d[b, c], conics[b, c, 0], conics[b, c, 1], conics[b, c, 2],
    opacities[b, c], colors[b, c], depths[b, c].unsqueeze(0),
    pix_coords, lb_sched, sorted_gs_id
)
# Optional background color (A5): passing bg_color enables it
render_colors_bg, render_depths_bg, render_alpha_bg = gauss_splat.calc_render(
    means2d[b, c], conics[b, c, 0], conics[b, c, 1], conics[b, c, 2],
    opacities[b, c], colors[b, c], depths[b, c].unsqueeze(0),
    pix_coords, lb_sched, sorted_gs_id,
    torch.tensor([0.2, 0.4, 0.6], device=means2d.device)
)
# Optional densification signals (A5 clip_lastids): pass a preallocated RastCtx
from gauss_splat.ops.rast_ctx import RastCtx, OutputConfig
rast_ctx = RastCtx()
rast_ctx.prealloc_if_need(1, 1, means2d.shape[-1], means2d.device, OutputConfig(alpha_max_enable=True, grad_abs_enable=True))
render_colors, render_depths, render_alpha = gauss_splat.calc_render(
    means2d[b, c], conics[b, c, 0], conics[b, c, 1], conics[b, c, 2],
    opacities[b, c], colors[b, c], depths[b, c].unsqueeze(0),
    pix_coords, lb_sched, sorted_gs_id, None, rast_ctx
)
# after backward: rast_ctx.alpha_max -> (B,C,N), rast_ctx.grad_abs -> (B,C,2,N)
```

---

### 4. spherical_harmonics

**Function**: Computes spherical harmonics for view-dependent color calculation.

**Location**: `gauss_splat.spherical_harmonics`

**Parameters**:

- `degrees_to_use` (int): Spherical harmonics degree, range 0-4
- `dirs` (Tensor): Direction vectors, shape (B, 3, N)
- `coeffs` (Tensor): Spherical harmonics coefficients, shape (B, K, 3, N), where K=(degrees_to_use+1)^2

**Return Values**:

- `output` (Tensor): Computed color values, shape (B, 3, N)

**Example**:

```python
colors = gauss_splat.spherical_harmonics(
    3, view_directions, sh_coefficients
)
```

---

### 5. gaussian_sort

**Function**: Sorts Gaussian points by depth for correct alpha blending.

**Location**: `gauss_splat.gaussian_sort`

**Parameters**:

- `lb_sched` (Tensor): Load balancing scheduling tensor, shape(B, C, schedule_num)
- `gaussian_cnt` (Tensor): Gaussian point count per tile, shape(B, C, tile_num, 1)
- `depths` (Tensor): Depth values, shape(B, C, tile_num, N)
- `gs_ids` (Tensor): Gaussian point IDs, shape(B, C, tile_num, N)
- `sorted_offset` (Tensor): Sorting offset, shape(B*C)
- `max_tile_gauss` (int): Maximum number of Gaussian points per tile

**Return Values**:

- `sorted_gs_ids` (Tensor): Sorted Gaussian point IDs, shape(totalGauss)

**Example**:

```python
sorted_gs_ids = gauss_splat.gaussian_sort(
    lb_sched_tensor, tile_sums, tile_depths,
    tile_gauss_ids, sorted_offset, max_tile_gauss
)
```

---

### 6. flash_gaussian_build_mask

**Function**: Builds tile masks for Gaussian Splatting for tile-based rendering optimization.

**Location**: `gauss_splat.flash_gaussian_build_mask`

**Parameters**:

- `means2d` (Tensor): 2D projection coordinates, shape (B, C, 2, N)
- `opacity` (Tensor): Opacities, shape (B, C, 1, N)
- `conics` (Tensor): Covariance inverse matrix, shape(B, C, 3, N)
- `covars2d` (Tensor): 2D covariance matrix, shape(B, C, 3, N)
- `depths` (Tensor): Depth values, shape (B, C, 1, N)
- `cnt` (Tensor): Valid Gaussian point count, shape (B, C)
- `tile_grid` (Tensor): Tile grid coordinates
- `image_width` (float): Image width
- `image_height` (float): Image height
- `tile_size` (int): Tile size, default 64

**Return Values**:

- `tile_sum` (Tensor): Gaussian point sum per tile, shape (B, C, tile_num, 1)
- `tile_offset` (Tensor): Tile offsets, shape (B, C, tile_num, 1)
- `tile_depths` (Tensor): Tile depths, shape (B, C, tile_num, N)
- `gauss_index` (Tensor): Gaussian point indices, shape (B, C, tile_num, N)

**Example**:

```python
tile_sums, tile_offsets, tile_depths, tile_gauss_ids = \
    gauss_splat.flash_gaussian_build_mask(
        means2d=means2d,
        opacity=opacities,
        conics=conics,
        covars2d=covars2d,
        depths=depths,
        cnt=cnt,
        tile_grid=tile_grid,
        image_width=1920,
        image_height=1080,
        tile_size=32
    )
```

---

### 7. gaussian_filter

**Function**: Filters Gaussian points based on depth range and validity.

**Location**: `gauss_splat.gaussian_filter`

**Parameters**:

- `means` (Tensor): 3D Gaussian center positions, shape(B, 3, N)
- `colors` (Tensor): Color values, shape(B, 3, N)
- `det` (Tensor): Covariance determinant, shape(B, C, N)
- `opacities` (Tensor): Opacities, shape(B, N)
- `means2d` (Tensor): 2D projection coordinates, shape(B, C, 2, N)
- `depths` (Tensor): Depth values, shape(B, C, N)
- `radius` (Tensor): Projection radii, shape(B, C, 2, N)
- `conics` (Tensor): Covariance inverse matrix, shape(B, C, 3, N)
- `covars2d` (Tensor): 2D covariance matrix, shape(B, C, 3, N)
- `compensations` (Tensor, optional): Compensation factors, shape(B, C, N)
- `width` (int): Image width
- `height` (int): Image height
- `near_plane` (float): Near plane distance
- `far_plane` (float): Far plane distance

**Return Values**:

- `means_culling`: Filtered 3D coordinates, shape(B, C, 3, N)
- `colors_culling`: Filtered colors, shape(B, C, 3, N)
- `means2d_culling`: Filtered 2D coordinates, shape(B, C, 2, N)
- `depths_culling`: Filtered depths, shape(B, C, N)
- `radius_culling`: Filtered radii, shape(B, C, 2, N)
- `covars2d_culling`: Filtered 2D covariances, shape(B, C, 3, N)
- `conics_culling`: Filtered covariance inverse matrices, shape(B, C, 3, N)
- `opacities_culling`: Filtered opacities, shape(B, C, N)
- `proj_filter`: Projection filter, shape(B, C, ceil(N/8))
- `cnt`: Number of valid points, shape(B, C)

---

### 8. get_render_schedule_cpp

**Function**: Obtains the rendering schedule for load balancing.

**Location**: `gauss_splat.get_render_schedule_cpp`

**Parameters**:

- `nums_tensor` (Tensor): Number of Gaussian points per tile. For shape (B, C, T), use an int64 CPU tensor; the schedule is returned on CPU. A 1D int64 input may be on CPU or NPU and returns the schedule on the same device.
- `num_bins` (int): Number of bins (number of vector processors)

**Return Values**:

- `lb_sched_tensor` (Tensor): Load balancing scheduling tensor, shape(B, C, M)

**Example**:

```python
vector_num = acl.get_device_capability(0, 1)[0]
lb_sched_tensor = gauss_splat.get_render_schedule_cpp(
    nums_tensor=tile_sums_cpu,
    num_bins=vector_num
)
```

---

### 9. fused_ssim

**Function**: Computes the mask-weighted mean of the structural similarity (SSIM) (3DGS semantics: the variances are not clamped, C1 = 1e-4, C2 = 9e-4) with autograd support. The underlying implementation dispatches by architecture: on A5 (arch35) the fused operators `aclnnFusedSsimForward` / `aclnnFusedSsimBackward` are used ([aclnnFusedSsimForward](kernels/aclnnFusedSsimForward_en.md), [aclnnFusedSsimBackward](kernels/aclnnFusedSsimBackward_en.md)); on A2/A3 (arch22) the retained arch22 operators (`ssim_map + 5 window moments`) provide the same scalar interface but do **not support `mask`** (passing `mask` raises `ValueError`).

**Location**: `gauss_splat.fused_ssim`

**Parameters**:

- `img1` (Tensor): Image, shape (B, C, H, W) or (C, H, W), float32, on NPU ((C, H, W) is normalized to (B, C, H, W) via unsqueeze(0) in the Python layer); numel must not exceed 2^31-1, and both H and W must not exceed 2^31-1-1024 (int32 tile geometry margin)
- `img2` (Tensor): Image, shape (B, C, H, W) or (C, H, W), float32; must have the same shape and device as `img1` (and likewise satisfies numel ≤ 2^31-1 and H/W ≤ 2^31-1-1024)
- `window_size` (int): Gaussian window size, an odd number from 1 to 15, default 7
- `sigma` (float): Standard deviation of the Gaussian window, default 0.75
- `mask` (Tensor, optional): Per-pixel weight `M`, float32, shape (H, W), (B, H, W) or (B, 1, H, W); the first two are normalized to (B, 1, H, W) via unsqueeze in the Python layer ((H, W) is broadcast over batches), then broadcast over channels to (B, C, H, W); values must be non-negative and finite, and fractional weights are allowed; negative values and NaN/±Inf do not raise an error and are sanitized to 0 in the computation (they do not contribute to any output statistic); `None` means an all-ones weight. Gradients with respect to `mask` are not supported

**Return Values**:

- `ssim` (Tensor): 0-dim scalar (mask-weighted mean); the backward pass calls `aclnnFusedSsimBackward` to produce the gradients of `img1` / `img2` with the same shapes as the inputs

**Example**:

```python
ssim = gauss_splat.fused_ssim(img1, img2, window_size=11, sigma=0.75, mask=loss_mask)   # 0-dim scalar
loss = 1.0 - ssim
loss.backward()
```

> Low-level bindings depend on the architecture: on arch35 `gauss_splat.gsplat_c.fused_ssim_forward(img1, img2, weight, mask, window_size)` returns the 5-tuple `(score, v_mu1, v_mu2, v_s12, v_s11)` (the four derivative coefficient maps: `v_mu1` = derivative coefficient of s with respect to mu1=G(x), `v_mu2` = derivative coefficient of s with respect to mu2=G(y), `v_s12` = derivative coefficient of s with respect to s12=G(x·y), `v_s11` = derivative coefficient of s with respect to s11=G(x²) which equals s22=G(y²) and carries the common factor 2 in the implementation; all four already include the `M / D_safe` normalization and are the unchanged forward outputs) and `gauss_splat.gsplat_c.fused_ssim_backward(grad_score, img1, img2, weight, v_mu1, v_mu2, v_s12, v_s11, None, window_size)` returns `(dx, dy)` (backward scales directly by `grad_score`); on arch22 the same binding names are used: forward returns `(ssim_map, mu1, mu2, S11, S22, S12)`; backward takes arguments in the order `grad_ssim_map, img1, img2, weight, mu1, mu2, S12, S11, S22, window_size` (the binding reorders them to the arch22 aclnn order `mu1, mu2, S11, S22, S12`) and the Python layer exposes the same scalar API, but without `mask` support (passing `mask` raises `ValueError`). `weight` is the length-16 Gaussian window built by `gauss_splat.ops.fused_ssim.make_ssim_weight(window_size, sigma)`. The `grad_score` entry only requires numel==1; the binding layer accepts any single-element shape such as 0-D or `[1,1]` and reshapes it to `(1,)` before the call (calling aclnn directly requires the shape to be strictly `(1,)`).

---
### 10. color_exposure

**Function**: Applies exposure processing to gaussian colors. Applies a learnable per-gaussian exposure affine transform (12 parameters), supporting both global and grid exposure modes, and filters invalid gaussians by `cnt`.

**Location**: `gauss_splat.color_exposure`

**Parameters**:

- `colors` (Tensor): Gaussian colors, shape (B, C, 3, N), float32; B is the batch, C the number of cameras per batch, and N the per-camera gaussian capacity
- `means2d` (Tensor): Projected 2D coordinates of the gaussians, shape (B, C, 2, N), float32 (used only in grid exposure mode)
- `exposure` (Tensor): Exposure parameters, float32; global exposure [12] / (3, 4) / (1, 1, 1, 12), grid exposure [W, H, D, 12] / [W, H, D, 3, 4] (every dimension ≥ 2 and W·H·D ≤ 2048, i.e. maximum 16×16×8)
- `cnt` (Tensor): Valid gaussian count per (batch, camera), shape (B, C), int32; comes from the upstream projection / filtering operator. Only the first `cnt[b, c]` gaussians of each camera are computed; the remaining positions output 0
- `width` (int): Width of the rendered image
- `height` (int): Height of the rendered image
- `clamp` (bool): Whether to clamp the output to zero, default: True
- `calc_exp_grad` (bool): Whether to compute the gradient of the exposure matrix, default: True

**Return Values**:

- `output` (Tensor): Transformed gaussian colors, shape (B, C, 3, N), float32; positions with `n >= cnt[b, c]` are 0

---

### 11. densify_split (A5)

**Function**: Fused operator for the Adaptive Density Control (ADC) stage of 3D Gaussian Splatting. Based on `clone_mask` / `split_mask`, it performs mask compaction, clone duplication, ordinary/long-axis split child geometry computation, and attribute scattering in a single launch.

**Location**: `gauss_splat.gsplat_c.densify_split` (registered only in A5/arch35 builds; not available on A2/A3)

**Parameters**:

- `means` (Tensor): Parent Gaussian means, shape `(3, N)`, float32
- `quats` (Tensor): Parent Gaussian quaternions, shape `(4, N)`, float32, normalized inside the kernel
- `raw_scales` (Tensor): Raw log scales, shape `(3, N)`, float32, copied directly for clones
- `raw_opacity` (Tensor): Raw opacity logits, shape `(N, 1)`, float32, output as `oo` for clones
- `scales` (Tensor): Activated scales `exp(raw_scales)`, shape `(3, N)`, float32
- `opacity` (Tensor): Base opacity of split children, shape `(N, 1)`, float32; ordinary split outputs it unchanged, long-axis split outputs `0.6 * opacity`
- `dc` (Tensor): Degree-0 features, shape `(kdc, 3, N)`, float32; pass an empty-shape tensor view when `kdc=0`
- `sh` (Tensor): Higher-order spherical harmonics features, shape `(ksh, 3, N)`, float32
- `features_do` (Tensor): Trainable features, shape `(kdo, 1, N)`, float32
- `ro` (Tensor): Read-only features, shape `(kro, 1, N)`, float32
- `clone_mask` (Tensor): Clone mask, shape `(N)`, uint8
- `split_mask` (Tensor): Split mask, shape `(N)`, uint8; should be mutually exclusive with `clone_mask`
- `noise` (Tensor): Standard normal noise, shape `(3, 2 * splits)` for ordinary split or `(3, 0)` for long-axis split, float32; column order is `dim * sampleCols + child * splits + rank`
- `clones` (int): Number of clones, must equal the number of non-zero elements in `clone_mask`
- `splits` (int): Number of split parents, must equal the number of non-zero elements in `split_mask`
- `long_axis` (int): 0=ordinary split, 1=long-axis split
- `edc` (int): EDC scale strategy switch for long-axis split, 0=disabled, 1=enabled

**Return Values**:

- `(om, oq, os, oo, odc, osh, odo, oro)` (tuple[Tensor]): Attributes of new Gaussians, with shapes `(3, M)`, `(4, M)`, `(3, M)`, `(M, 1)`, `(kdc, 3, M)`, `(ksh, 3, M)`, `(kdo, 1, M)`, `(kro, 1, M)`, where `M = clones + 2 * splits`; output order is the clone segment, split child0 segment, and split child1 segment, with ascending source indices within each segment

**Notes**: Inputs and outputs are contiguous tensors in channel-first layout; `n/m/k*/sampleCols/blocks` are derived from tensor shapes by the binding. Training-side `split()` / `duplicate()` integration is the caller's responsibility; see [aclnnDensifySplit](kernels/aclnnDensifySplit_en.md) for full constraints, attributes, and call examples.

---

### 12. quat_to_rotmat

**Function**: Converts quaternions into 3×3 rotation matrices (A5 / arch35 only), with autograd support. Uses the channel-first layout with `quat` channels ordered as wxyz; degenerate inputs (`norm_sq < 1e-7`) produce the identity matrix in forward and all zeros in backward.

**Location**: `gauss_splat.quat_to_rotmat`; underlying interfaces are `gauss_splat.gsplat_c.quat_to_rotmat_fwd` and `gauss_splat.gsplat_c.quat_to_rotmat_bwd`

**Parameters**:

- `quat` (Tensor): Raw (un-normalized) quaternions, shape (B, 4, N), float32, contiguous NPU tensor; channels `c=0..3` are (w, x, y, z) in order
- Backward input `v_rotmat` (Tensor): Upstream gradient of the rotation matrix, shape (B, 3, 3, N), float32, contiguous NPU tensor; passed automatically by autograd, or explicitly when calling `gauss_splat.gsplat_c.quat_to_rotmat_bwd(quat, v_rotmat)` directly

**Return Values**:

- `rotmat` (Tensor): Rotation matrix, shape (B, 3, 3, N), float32; `rotmat[b, i, j, n] = R[i][j]`
- Backward output `v_quat` (Tensor): Quaternion gradient, shape (B, 4, N), float32, channels ordered as wxyz

**Constraints**:

- Only Ascend 950PR/Ascend 950DT (arch35) is supported; other products are not supported
- Only float32, ND contiguous tensors are supported; empty tensors are not supported; B≥1, N≥1, B·N≤2^31−1; B and N must match across all parameters of the same interface
- Degenerate semantics: When `norm_sq = w²+x²+y²+z² < 1e-7` (FP32 strict less-than), forward outputs bitwise the identity matrix (diagonal 1.0, off-diagonal +0.0), and backward outputs bitwise all +0.0 (the degenerate branch takes precedence over NaN/Inf propagation)
- NaN/Inf in the input propagates according to IEEE floating-point rules without special handling (except for the degenerate branch)
- Autograd support: `quat_to_rotmat` is a `torch.autograd.Function` wrapper; forward calls `quat_to_rotmat_fwd` and saves the raw `quat`, backward calls `quat_to_rotmat_bwd`; non-contiguous inputs are converted to contiguous automatically
- For details of the underlying aclnn interfaces, see [aclnnQuatToRotmatFwd](kernels/aclnnQuatToRotmatFwd_en.md) and [aclnnQuatToRotmatBwd](kernels/aclnnQuatToRotmatBwd_en.md)

**Example**:

```python
import torch
import gauss_splat

quat = torch.randn(2, 4, 17, device="npu", dtype=torch.float32, requires_grad=True)
rotmat = gauss_splat.quat_to_rotmat(quat)   # (2, 3, 3, 17)
rotmat.sum().backward()
print(rotmat.shape, quat.grad.shape)        # (2, 3, 3, 17), (2, 4, 17)
```

### 12. densify_split (A5)

**Function**: Fused operator for the Adaptive Density Control (ADC) stage of 3D Gaussian Splatting. Based on `clone_mask` / `split_mask`, it performs mask compaction, clone duplication, ordinary/long-axis split child geometry computation, and attribute scattering in a single launch.

**Location**: `gauss_splat.gsplat_c.densify_split` (registered only in A5/arch35 builds; not available on A2/A3)

**Parameters**:

- `means` (Tensor): Parent Gaussian means, shape `(3, N)`, float32
- `quats` (Tensor): Parent Gaussian quaternions, shape `(4, N)`, float32, normalized inside the kernel
- `raw_scales` (Tensor): Raw log scales, shape `(3, N)`, float32, copied directly for clones
- `raw_opacity` (Tensor): Raw opacity logits, shape `(N, 1)`, float32, output as `oo` for clones
- `scales` (Tensor): Activated scales `exp(raw_scales)`, shape `(3, N)`, float32
- `opacity` (Tensor): Base opacity of split children, shape `(N, 1)`, float32; ordinary split outputs it unchanged, long-axis split outputs `0.6 * opacity`
- `dc` (Tensor): Degree-0 features, shape `(kdc, 3, N)`, float32; pass an empty-shape tensor view when `kdc=0`
- `sh` (Tensor): Higher-order spherical harmonics features, shape `(ksh, 3, N)`, float32
- `features_do` (Tensor): Trainable features, shape `(kdo, 1, N)`, float32
- `ro` (Tensor): Read-only features, shape `(kro, 1, N)`, float32
- `clone_mask` (Tensor): Clone mask, shape `(N)`, uint8
- `split_mask` (Tensor): Split mask, shape `(N)`, uint8; should be mutually exclusive with `clone_mask`
- `noise` (Tensor): Standard normal noise, shape `(3, 2 * splits)` for ordinary split or `(3, 0)` for long-axis split, float32; column order is `dim * sampleCols + child * splits + rank`
- `clones` (int): Number of clones, must equal the number of non-zero elements in `clone_mask`
- `splits` (int): Number of split parents, must equal the number of non-zero elements in `split_mask`
- `long_axis` (int): 0=ordinary split, 1=long-axis split
- `edc` (int): EDC scale strategy switch for long-axis split, 0=disabled, 1=enabled

**Return Values**:

- `(om, oq, os, oo, odc, osh, odo, oro)` (tuple[Tensor]): Attributes of new Gaussians, with shapes `(3, M)`, `(4, M)`, `(3, M)`, `(M, 1)`, `(kdc, 3, M)`, `(ksh, 3, M)`, `(kdo, 1, M)`, `(kro, 1, M)`, where `M = clones + 2 * splits`; output order is the clone segment, split child0 segment, and split child1 segment, with ascending source indices within each segment

**Notes**: Inputs and outputs are contiguous tensors in channel-first layout; `n/m/k*/sampleCols/blocks` are derived from tensor shapes by the binding. Training-side `split()` / `duplicate()` integration is the caller's responsibility; see [aclnnDensifySplit](kernels/aclnnDensifySplit_en.md) for full constraints, attributes, and call examples.

---

## Data Type Description

### Tensor Device Requirements

Operator inputs generally reside on NPU. `get_render_schedule_cpp` is an exception: its batched input must be an int64 CPU tensor, and callers may move the returned schedule to NPU.

### Data Format

- **Position coordinates**: 3D coordinates in the world coordinate system (x, y, z)
- **Quaternions**: Quaternions used to represent rotation (w, x, y, z)
- **Scales**: Scale factors in log space, converted through `torch.exp(scales)` during rendering
- **Opacities**: In logit form, converted through `torch.sigmoid(opacities)` during rendering
- **Spherical harmonics coefficients**: When `splats["is_channel_first"]=True`, Rasterizer uses `splats["sh"]` with shape (K, 3, N); with the default N-first layout the shape is (N, K, 3). K is the number of coefficients. The separate `spherical_harmonics` API always uses `dirs` (B, 3, N) and `coeffs` (B, K, 3, N).

### Camera Model

Three camera models are supported:

- **pinhole**: Pinhole camera model
- **ortho**: Orthographic projection
- **fisheye**: Fisheye lens

### Render Mode

`render_mode` accepts "RGB", "D", "ED", "RGB+D", and "RGB+ED". The current `Rasterizer` only validates the label. All labels use the same color and depth calculation path and return `(render_colors, render_depth, info)`.

This parameter currently provides no color-only, depth-only, or separate `ED` calculation branch. Select the corresponding returned tensor when only one output is needed; the mode label does not omit calculation of the other output.

---

## Complete Rendering Pipeline Example

```python
import torch
import gauss_splat

# 1. Initialize the rasterizer
rasterizer = gauss_splat.Rasterizer()

# 2. Prepare Gaussian point cloud data
N = 10000  # Number of Gaussian points
splats = {
    "means": torch.randn(3, N, device='npu:0'),           # Positions
    "quats": torch.randn(4, N, device='npu:0'),           # Quaternions
    "scales": torch.randn(3, N, device='npu:0'),          # Scales (log space)
    "opacities": torch.randn(N, device='npu:0'),          # Opacities (logits)
    "sh": torch.randn(16, 3, N, device='npu:0'),          # SH coefficients for degrees 0 to 3
    "is_channel_first": True,                             # channel-first (recommended, avoids conversion)
}

# 3. Prepare camera parameters
C = 1  # Number of cameras
camtoworlds = torch.eye(4, device='npu:0').unsqueeze(0).expand(C, -1, -1)
Ks = torch.tensor([
    [500.0, 0.0, 960.0],
    [0.0, 500.0, 540.0],
    [0.0, 0.0, 1.0]
], device='npu:0').unsqueeze(0).expand(C, -1, -1)

# 4. Render
render_colors, render_depths, info = rasterizer.rasterization(
    cam=(camtoworlds, Ks, "RGB"),
    size=(1920, 1080),
    tile_size=32,
    active_sh_degree=3,
    splats=splats,
    camera_model="pinhole"
)

print(f"Rendered color shape: {render_colors.shape}")  # (1, 1080, 1920, 3)
print(f"Rendered depth shape: {render_depths.shape}")  # (1, 1080, 1920, 1)
```

---

## Version Information

- Copyright © 2026 Huawei Technologies Co., Ltd.
- License: CANN Open Software License Agreement Version 2.0

---
