# Gauss Splat 接口说明文档

## 概述

`gauss_splat` 是一个基于华为昇腾NPU的高斯溅射（Gaussian Splatting）渲染库，提供了完整的3D高斯渲染流水线。该库包含投影、排序、渲染等核心操作，支持可微分渲染。

## 对外接口列表

以下列出当前仓库 `gauss_splat` 的 Python 接口。`arch22` 和 `arch35` 的 3DGS 路径共用这套接口；

### 1. Rasterizer 类

**功能**: 高斯溅射光栅化器，提供完整的渲染流水线。

**位置**: `gauss_splat.Rasterizer`

该高层接口在内部将 `vi` 和 `sigma` 初始化为 1；调用方不能通过 `rasterization()` 传入自定义值，返回的 `info` 也不包含 `vi_culling`。需要这些量时使用下方的投影函数接口。

#### 主要方法

##### `rasterization()`

渲染3D高斯点云到2D图像。

**参数**:

- `cam` (Tuple): 相机参数元组
  - `camtoworlds` (Tensor): 相机到世界变换矩阵，形状 (C, 4, 4)
  - `Ks` (Tensor): 相机内参矩阵，形状 (C, 3, 3)
  - `render_mode` (str): 模式标识，可选值: "RGB", "D", "ED", "RGB+D", "RGB+ED"；当前实现仅校验标识，不据此切换渲染计算或返回值，详见[渲染模式](#渲染模式)
- `size` (Tuple): 图像尺寸 (width, height)
- `tile_size` (int): 分块大小，默认为32
- `active_sh_degree` (int): 激活的球谐函数阶数
- `splats` (dict): 高斯点云字典。下列形状为 **channel-first**（`is_channel_first=True`）；默认 N-first 时依次为 `(N, 3)`、`(N, 4)`、`(N, 3)`、`(N,)`、`(N, K, 3)`。包含:
  - `is_channel_first` (bool, optional): 参数布局开关。`True` 为 channel-first，`False`（默认）为 N-first；**建议显式传入**，避免布局歧义。如追求性能，建议外部调用方自行将数据转换为 channel-first 并传 `True`，避免算子内部每次调用做布局转换
  - `means` (Tensor): 高斯中心位置，形状 (3, N)
  - `quats` (Tensor): 四元数表示旋转，形状 (4, N)
  - `scales` (Tensor): 缩放参数（log空间），形状 (3, N)
  - `opacities` (Tensor): 不透明度（logits），形状 (N,)
  - `sh` (Tensor): 合并后的球谐系数，形状 (K, 3, N)，其中 K 至少为 (active_sh_degree + 1)²
  - `bg_color` (Tensor/tuple/list, optional): A5 `clip_lastids` 专用背景色 RGB，形状 (3,)；None 表示关闭；传入即启用背景色；Tensor 可设置 `requires_grad`。
  - `alpha_max_enable` (bool, optional): A5 `clip_lastids` 下是否预分配并输出 Per-Gaussian 最大 `α·T` 稠密化信号，默认 False。该开关在初始化时确定，运行期不支持切换。
  - `grad_abs_enable` (bool, optional): A5 `clip_lastids` 下是否预分配并输出绝对值梯度稠密化信号，默认 False。该开关在初始化时确定，运行期不支持切换。
  - `camera_grad_enable` (bool, optional): 是否启用相机位姿（外参/内参）梯度输出，默认 False。**统一控制所有相机位姿梯度路径**：为 True 时，A5 下在 `RastCtx` 预分配 `v_viewmats`/`v_ks`、置 `support_features` bit4 并返回投影路径的 `viewmats`/`Ks` 梯度，同时 SH 方向路径（`sh_preprocess`）回传 `camtoworlds` 的平移分量梯度；为 False 时两条路径均不产生相机梯度（即使对 `camtoworlds`/`viewmats`/`Ks` 设置 `requires_grad` 也不会回传）。该开关在初始化时确定，运行期不支持切换。
- `camera_model` (str): 相机模型，可选值: "pinhole", "ortho", "fisheye"，默认为"pinhole"

**返回值**:

- `render_colors` (Tensor): 渲染的颜色图像，形状 (C, H, W, 3)
- `render_depth` (Tensor): 渲染的深度图像，形状 (C, H, W, 1)
- `info` (dict): 元数据字典，包含:
  - `gaussian_ids`: A5 单视角下参与投影的原始高斯点ID，形状 (cnt,)；其他路径为 None
  - `means2d`: 2D投影坐标，形状 (B, C, 2, N)
  - `radii`: 投影半径，形状 (B, C, 2, N)
  - `width`: 图像宽度
  - `height`: 图像高度
  - `n_cameras`: 相机数量

**示例**:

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

> **`alpha_max_enable`/`grad_abs_enable` 稠密化信号的使用限制：不支持多图 overlap。** 开启这两个信号时，当前实现只支持“一次 forward → 一次 backward → 再处理下一张图”的顺序调用。不要在同一个 `Rasterizer` 上先 forward 多张图、再统一 backward（包括梯度累积、多 loss 合并、checkpoint 重算等会让多个计算图同时存活的场景）。`RastCtx` 中的 `alpha_max`、`grad_abs` 的 buffer 会跨图复用，长期保留 `info`/输出还会拖住 autograd 节点和显存。若业务需要多图累积，需要为每个 graph 提供独立的 `RastCtx`/信号 buffer（当前未提供），或改为逐图 forward→backward 完成后再处理下一张。未开启这两个信号时，本条限制不涉及这两个 buffer。

> **相机位姿梯度（`camera_grad_enable`）使用说明：** `camera_grad_enable` 统一控制所有相机位姿梯度。开启时：A5（arch35）下启用投影反向的相机梯度输出（`v_viewmats`/`v_ks` 缓冲与 `support_features` bit4，位姿梯度经 `torch.inverse` 的可微求逆反向回传），同时所有架构下启用 SH 方向路径（`sh_preprocess`）的 `camtoworlds` 平移分量梯度回传。启用需满足：`splats["camera_grad_enable"]=True`，且对需要梯度的相机输入设置 `requires_grad`。关闭时上述两条路径均不返回相机梯度，即使设置 `requires_grad` 也不会回传。`v_viewmats`/`v_ks` 为 `RastCtx` 预分配缓冲，反向以 `AtomicAdd` 累加，每步反向前由 `RastCtx` 自动清零。Atlas A2/A3 不支持投影相机梯度（`v_viewmats`/`v_ks` 保持 0），开启后仅 SH 路径的 `camtoworlds` 平移梯度可回传（该路径下 `Ks` 无梯度）。多图限制与上面的稠密化信号相同：请按“一张图 forward→backward 完成后再处理下一张”。

---

### 2. projection_three_dims_gaussian_fused

**功能**: 3D高斯投影融合操作，将3D高斯投影到2D平面并进行裁剪。

**位置**: `gauss_splat.projection_three_dims_gaussian_fused`

**参数**:

- `means` (Tensor): 高斯中心位置，形状 (B, N, 3)
- `colors` (Tensor): 颜色值，形状 (B, 3, N)
- `covars` (Tensor, optional): 协方差矩阵，形状 (B, N, 3, 3)。与quat/scales互斥
- `quat` (Tensor, optional): 四元数表示旋转，形状 (B, N, 4)。与covars互斥
- `scales` (Tensor, optional): 缩放参数，形状 (B, N, 3)。与quat一起使用
- `opacities` (Tensor): 不透明度，形状 (B, N)
- `viewmats` (Tensor): 视图变换矩阵，形状 (B, C, 4, 4)
- `ks` (Tensor): 相机内参矩阵，形状 (B, C, 3, 3)
- `vi` (Tensor): 可见性权重，形状 (B, C, N)
- `sigma` (Tensor): 过滤尺度，形状 (1,)
- `rast_ctx` (RastCtx, optional): 光栅化上下文，默认自动创建。A5 下如需投影反向的相机位姿梯度，需先以 `OutputConfig(camera_grad_enable=True)` 调用 `prealloc_if_need` 预分配 `v_viewmats`/`v_ks`；反向据此置 `support_features` bit4（该门控仅控制投影反向的相机梯度输出，仅设 `requires_grad` 不会启用；SH 路径 `camtoworlds` 平移梯度的回传由 `rasterization` 的 `splats["camera_grad_enable"]` 统一控制）
- `width` (int): 图像宽度
- `height` (int): 图像高度
- `eps` (float): 加到投影后2D协方差矩阵两个对角元素上的正则项，默认0.3；不是最小高斯半径筛选阈值
- `near_plane` (float): 近平面距离，默认0.01
- `far_plane` (float): 远平面距离，默认1e10
- `calc_compensations` (bool): 是否计算补偿因子，默认False
- `camera_model` (str): 相机模型，默认"pinhole"

**返回值**:

- `means2d` (Tensor): 2D投影坐标，形状 (B, C, 2, N)
- `depths` (Tensor): 深度值，形状 (B, C, N)
- `conics` (Tensor): 2D协方差逆矩阵（锥形参数），形状 (B, C, 3, N)
- `opacities` (Tensor): 过滤后的不透明度，形状 (B, C, N)
- `radius` (Tensor): 投影半径，形状 (B, C, 2, N)
- `covars2d` (Tensor): 2D协方差矩阵，形状 (B, C, 3, N)
- `colors` (Tensor): 过滤后的颜色，形状 (B, C, 3, N)
- `cnt` (Tensor): 有效高斯点数量, 形状 (B, C)
- `proj_filter` (Tensor): 投影可见性过滤结果；A2/A3 上形状为 (B, C, ceil(N/8))
- `vi_culling` (Tensor): 过滤后的可见性，形状 (B, C, N)

> **投影相机位姿梯度**：仅当 `rast_ctx` 以 `OutputConfig(camera_grad_enable=True)` 预分配了 `v_viewmats`/`v_ks` 时，投影反向才会返回 `viewmats`/`ks` 的梯度（`support_features` bit4）；该开关仅控制投影反向输出，仅对输入设 `requires_grad` 不会自动启用。SH 方向路径 `sh_preprocess` 的 `camtoworlds` 平移梯度由 `rasterization` 的 `splats["camera_grad_enable"]` 统一控制（所有架构可用，关闭时不再回传）。仅 A5（arch35）支持投影相机梯度。

**示例**:

```python
means2d, depths, conics, opacities, radius, covars2d, colors, cnt, proj_filter, vi_culling = \
    gauss_splat.projection_three_dims_gaussian_fused(
        means, colors, None, quats, scales, opacities,
        viewmats, Ks, vi, sigma, None, 1920, 1080
    )
```

---

### 3. calc_render

**功能**: 计算高斯溅射渲染，执行 alpha 混合和深度计算。A5 `clip_lastids` 下还会返回逐像素 `alpha`。

**位置**: `gauss_splat.calc_render`

此函数一次处理一个 batch 中的一台相机；`N` 是该视角下的高斯点槽位数。每个高斯点只有一个锥形参数分量和一个不透明度，因此这四项是 `(N,)`，而非投影函数输出的 `(B, C, N)`。调用前要先选定 batch 和相机索引。

**参数**:

- `means` (Tensor): 2D高斯中心坐标，形状 (2, N)
- `conic0s` (Tensor): 协方差逆矩阵元素0，形状 (N,)
- `conic1s` (Tensor): 协方差逆矩阵元素1，形状 (N,)
- `conic2s` (Tensor): 协方差逆矩阵元素2，形状 (N,)
- `opacities` (Tensor): 不透明度，形状 (N,)
- `colors` (Tensor): 颜色，形状 (3, N)
- `depths` (Tensor, optional): 深度值，形状 (1, N)。如为None则不渲染深度
- `tile_coords` (Tensor): 分块坐标，形状 (tileNum, 2, nPixel)
- `offsets` (Tensor): 偏移量，形状 (vectorCnt + (TileNum * 2))
- `sorted_gs_ids` (Tensor): 排序后的高斯点ID，形状 (totalGauss)
- `bg_color` (Tensor, optional): 背景色 RGB，形状 (3,)，float32；None 表示关闭。`calc_render` 仅支持 A5 `clip_lastids` 后端。需与输入同 device；传入 `requires_grad=True` 的张量时，反向返回 `dL/dbg = Σ T_K·v_color`；是否加入优化器由调用方决定。
- `rast_ctx` (RastCtx, optional): 光栅化上下文，默认自动创建。A5 `clip_lastids` 下，`alpha_max/grad_abs` 不是函数返回值，而是写进 `rast_ctx` 里：
  - 先告诉它要哪几个信号：`prealloc_if_need(..., OutputConfig(alpha_max_enable=..., grad_abs_enable=...))`。要 `alpha_max` 就把 `alpha_max_enable` 传 `True`；要 `grad_abs` 就把 `grad_abs_enable` 传 `True`；不要就传 `False`。
  - 反向时只往“已经要了的”那几块内存里写；没要的保持 `None`，也不会算。
  - 写之前 `CalcRender.backward` 会先把它们清零，不用你自己清。
  - 最好两个一起开或一起关。只开一个的话，`info` 里只有开的那一个；而且后面 projection 做信号重映射时要求两个都在，只开一个就不会走重映射。
  - 如果你是绕过 `calc_render` 直接调底层 aclnn 算子，那就得自己清零，并且自己把 `support_features` 传进去。
  - `calc_render` 仅支持 A5 `clip_lastids` 后端；其他后端会直接抛出错误。

**返回值**（三元组）: `color, depth, alpha = calc_render(...)`

- `color` (Tensor): 渲染颜色，形状 (3, tileNum, nPixel)
- `depth` (Tensor | None): 渲染深度，形状 (1, tileNum, nPixel)；未提供 `depths` 时为 `None`
- `alpha` (Tensor | None): 逐像素 `alpha = 1 - T_K`，形状 (tileNum, nPixel)；`clip_gsids`（A2/A3）返回 `None`

> A5 `clip_lastids` 下 alpha 与颜色在同一次前向中返回，反向可接收 `∂L/∂alpha`（底层通过可选输入 `vAlpha`）；`clip_gsids` 无 alpha。
> 空 tile 的 `alpha` 恒为 0（`T_K = 1`）。`Rasterizer.rasterize` 仍返回 `(colors, depths, alphas, meta)`。

> 稠密化信号不是返回值，而是写入 `rast_ctx` 的 buffer：`alpha_max` 为每个高斯球在覆盖像素上的最大混合权重 `max(α·T)`，`grad_abs` 为 `(Σ|∂L/∂μ_x|, Σ|∂L/∂μ_y|)`，按 `[B,C,N]`/`[B,C,2,N]` 组织，供 `DensifyLongAxisSplitStrategy` 等消费。
>
> 底层 `aclnnCalcRenderBwdClipLastids` 的 `support_features` 掩码（`1 << 2`=alphaMax，`1 << 3`=gradAbs）由 gauss_splat 的 C++ 包装层（csrc）根据 `alphaMax`/`gradAbs` 是否传入自动置位，`calc_render` 调用方无需单独传掩码。是否启用由初始化时的 `alpha_max_enable`/`grad_abs_enable` 决定，运行期不支持切换。
>
> **多图限制**：开启稠密化信号时，`rast_ctx.alpha_max/grad_abs` 是跨图复用的预分配 buffer，同一 `RastCtx` 不支持“先 forward 多张图、再统一 backward”。多图 overlap 时后一次 forward/backward 会覆盖前一次的信号，`info` 会串数据，并可能触发 `modified by an inplace operation` version 错误。请按“一张图 forward→backward 完成后再处理下一张”使用，或为每个 graph 使用独立的 `RastCtx`/信号 buffer（当前未提供）。

**示例**:

```python
b, c = 0, 0  # pix_coords、lb_sched 和 sorted_gs_id 也须对应此视角
render_colors, render_depths, render_alpha = gauss_splat.calc_render(
    means2d[b, c], conics[b, c, 0], conics[b, c, 1], conics[b, c, 2],
    opacities[b, c], colors[b, c], depths[b, c].unsqueeze(0),
    pix_coords, lb_sched, sorted_gs_id
)
# 可选背景色（A5）：传入 bg_color 即启用
render_colors_bg, render_depths_bg, render_alpha_bg = gauss_splat.calc_render(
    means2d[b, c], conics[b, c, 0], conics[b, c, 1], conics[b, c, 2],
    opacities[b, c], colors[b, c], depths[b, c].unsqueeze(0),
    pix_coords, lb_sched, sorted_gs_id, torch.tensor([0.2, 0.4, 0.6], device=means2d.device)
)
# 可选稠密化信号（A5 clip_lastids）：传入已 prealloc 的 RastCtx
from gauss_splat.ops.rast_ctx import RastCtx, OutputConfig
rast_ctx = RastCtx()
rast_ctx.prealloc_if_need(1, 1, means2d.shape[-1], means2d.device, OutputConfig(alpha_max_enable=True, grad_abs_enable=True))
render_colors, render_depths, render_alpha = gauss_splat.calc_render(
    means2d[b, c], conics[b, c, 0], conics[b, c, 1], conics[b, c, 2],
    opacities[b, c], colors[b, c], depths[b, c].unsqueeze(0),
    pix_coords, lb_sched, sorted_gs_id, None, rast_ctx
)
# backward 之后：rast_ctx.alpha_max -> (B,C,N), rast_ctx.grad_abs -> (B,C,2,N)
```

---

### 4. spherical_harmonics

**功能**: 计算球谐函数，用于视角相关的颜色计算。

**位置**: `gauss_splat.spherical_harmonics`

**参数**:

- `degrees_to_use` (int): 球谐函数阶数，范围0-4
- `dirs` (Tensor): 方向向量，形状 (B, 3, N)
- `coeffs` (Tensor): 球谐系数，形状 (B, K, 3, N)，其中K=(degrees_to_use+1)²

**返回值**:

- `output` (Tensor): 计算得到的颜色值，形状 (B, 3, N)

**示例**:

```python
colors = gauss_splat.spherical_harmonics(
    3, view_directions, sh_coefficients
)
```

---

### 5. gaussian_sort

**功能**: 对高斯点按深度进行排序，用于正确的alpha混合。

**位置**: `gauss_splat.gaussian_sort`

**参数**:

- `lb_sched` (Tensor): 负载均衡调度张量，形状 (B, C, schedule_num)
- `gaussian_cnt` (Tensor): 每个tile的高斯点计数，形状 (B, C, tile_num, 1)
- `depths` (Tensor): 深度值，形状 (B, C, tile_num, N)
- `gs_ids` (Tensor): 高斯点ID，形状 (B, C, tile_num, N)
- `sorted_offset` (Tensor): 排序偏移量，形状 (B*C)
- `max_tile_gauss` (int): 单个tile最大高斯点数

**返回值**:

- `sorted_gs_ids` (Tensor): 排序后的高斯点ID，一维展平张量，形状 (totalGauss)

**示例**:

```python
sorted_gs_ids = gauss_splat.gaussian_sort(
    lb_sched_tensor, tile_sums, tile_depths,
    tile_gauss_ids, sorted_offset, max_tile_gauss
)
```

---

### 6. flash_gaussian_build_mask

**功能**: 构建高斯溅射的tile掩码，用于分块渲染优化。

**位置**: `gauss_splat.flash_gaussian_build_mask`

**参数**:

- `means2d` (Tensor): 2D投影坐标，形状 (B, C, 2, N)
- `opacity` (Tensor): 不透明度，形状 (B, C, 1, N)
- `conics` (Tensor): 协方差逆矩阵，形状 (B, C, 3, N)
- `covars2d` (Tensor): 2D协方差矩阵，形状  (B, C, 3, N)
- `depths` (Tensor): 深度值，形状 (B, C, 1, N)
- `cnt` (Tensor): 有效高斯点计数，形状 (B, C)
- `tile_grid` (Tensor): tile网格坐标
- `image_width` (float): 图像宽度
- `image_height` (float): 图像高度
- `tile_size` (int): tile大小，默认64

**返回值**:

- `tile_sum` (Tensor): 每个tile的高斯点和，形状(B, C, tile_num, 1)
- `tile_offset` (Tensor): tile偏移量，形状(B, C, tile_num, 1)
- `tile_depths` (Tensor): tile深度，形状(B, C, tile_num, N)
- `gauss_index` (Tensor): 高斯点索引，形状(B, C, tile_num, N)

**示例**:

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

**功能**: 根据深度范围和有效性过滤高斯点。

**位置**: `gauss_splat.gaussian_filter`

**参数**:

- `means` (Tensor): 3D高斯中心位置，形状 (B, 3, N)
- `colors` (Tensor): 颜色值，形状 (B, 3, N)
- `det` (Tensor): 协方差行列式，形状 (B, C, N)
- `opacities` (Tensor): 不透明度，形状 (B, N)
- `means2d` (Tensor): 2D投影坐标，形状 (B, C, 2, N)
- `depths` (Tensor): 深度值，形状 (B, C, N)
- `radius` (Tensor): 投影半径，形状 (B, C, 2, N)
- `conics` (Tensor): 协方差逆矩阵，形状 (B, C, 3, N)
- `covars2d` (Tensor): 2D协方差矩阵，形状 (B, C, 3, N)
- `compensations` (Tensor, optional): 补偿因子，形状 (B, C, N)
- `width` (int): 图像宽度
- `height` (int): 图像高度
- `near_plane` (float): 近平面距离
- `far_plane` (float): 远平面距离

**返回值**:

- `means_culling`: 过滤后的3D坐标，形状 (B, C, 3, N)
- `colors_culling`: 过滤后的颜色，形状 (B, C, 3, N)
- `means2d_culling`: 过滤后的2D坐标，形状 (B, C, 2, N)
- `depths_culling`: 过滤后的深度，形状 (B, C, N)
- `radius_culling`: 过滤后的半径，形状 (B, C, 2, N)
- `covars2d_culling`: 过滤后的2D协方差，形状 (B, C, 3, N)
- `conics_culling`: 过滤后的协方差逆矩阵，形状 (B, C, 3, N)
- `opacities_culling`: 过滤后的不透明度，形状 (B, C, N)
- `proj_filter`: 投影过滤器，形状 (B, C, ceil(N/8))
- `cnt`: 有效点数量，形状 (B, C)

---

### 8. get_render_schedule_cpp

**功能**: 获取渲染调度方案，用于负载均衡。

**位置**: `gauss_splat.get_render_schedule_cpp`

**参数**:

- `nums_tensor` (Tensor): 每个 tile 的高斯点数量。形状为 (B, C, T) 时必须是 int64 CPU 张量，返回的调度结果也在 CPU；一维 int64 输入可在 CPU 或 NPU，结果保留输入设备。
- `num_bins` (int): 分箱数量（向量处理器数量）

**返回值**:

- `lb_sched_tensor` (Tensor): 负载均衡调度张量，形状 (B, C, M)

**示例**:

```python
vector_num = acl.get_device_capability(0, 1)[0]
lb_sched_tensor = gauss_splat.get_render_schedule_cpp(
    nums_tensor=tile_sums_cpu,
    num_bins=vector_num
)
```

---

### 9. fused_ssim

**功能**: 计算结构相似度（SSIM）的 mask 加权均值（3DGS 语义：方差不做截断，C1 = 1e-4，C2 = 9e-4），支持自动求导。底层按架构分流：A5（arch35）为融合算子 `aclnnFusedSsimForward` / `aclnnFusedSsimBackward`（[aclnnFusedSsimForward](kernels/aclnnFusedSsimForward.md)、[aclnnFusedSsimBackward](kernels/aclnnFusedSsimBackward.md)）；A2/A3（arch22）经保留的 arch22 接口算子（`ssim_map + 5 个窗口矩`）提供相同的标量接口，但**不支持 `mask`**（传 `mask` 会抛 `ValueError`）。

**位置**: `gauss_splat.fused_ssim`

**参数**:

- `img1` (Tensor): 图像，形状 (B, C, H, W) 或 (C, H, W)，float32，位于 NPU（(C, H, W) 在 Python 层经 unsqueeze(0) 归一化为 (B, C, H, W)）；元素个数不超过 2^31-1，H、W 均不超过 2^31-1-1024（int32 tile 几何余量）
- `img2` (Tensor): 图像，形状 (B, C, H, W) 或 (C, H, W)，float32，须与 `img1` 同形状、同设备（同样满足元素个数 ≤ 2^31-1、H/W ≤ 2^31-1-1024）
- `window_size` (int): 高斯窗大小，奇数 1~15，默认 7
- `sigma` (float): 高斯窗标准差，默认 0.75
- `mask` (Tensor, 可选): 逐像素权重 `M`，float32，形状 (H, W)、(B, H, W) 或 (B, 1, H, W)，前两种在 Python 层分别经 unsqueeze 归一化为 (B, 1, H, W)（(H, W) 广播到各批次），再按通道广播到 (B, C, H, W)；取值须非负且有限，允许分数权重；负数、NaN、±Inf 不报错，计算时按 0 净化（不参与任何输出统计）；`None` 表示全 1 权重。不支持对 `mask` 求梯度

**返回值**:

- `ssim` (Tensor): 0 维标量（mask 加权均值）；反向传播经 `aclnnFusedSsimBackward` 得到 `img1` / `img2` 的梯度，形状与输入一致

**示例**:

```python
ssim = gauss_splat.fused_ssim(img1, img2, window_size=11, sigma=0.75, mask=loss_mask)   # 0 维标量
loss = 1.0 - ssim
loss.backward()
```

> 底层绑定按架构不同：arch35 下 `gauss_splat.gsplat_c.fused_ssim_forward(img1, img2, weight, mask, window_size)` 返回 5 元组 `(score, v_mu1, v_mu2, v_s12, v_s11)`（四张导数系数图含义：`v_mu1` 为 s 对 mu1=G(x) 的导数系数，`v_mu2` 为 s 对 mu2=G(y) 的导数系数，`v_s12` 为 s 对 s12=G(x·y) 的导数系数，`v_s11` 为 s 对 s11=G(x²) 的导数系数且与 s22=G(y²) 相同、实现含公共因子 2；四图均已含 `M / D_safe` 归一化，为前向的原样输出），`gauss_splat.gsplat_c.fused_ssim_backward(grad_score, img1, img2, weight, v_mu1, v_mu2, v_s12, v_s11, None, window_size)` 返回 `(dx, dy)`（反向直接以 `grad_score` 缩放）；arch22 下使用同名绑定：前向返回 `(ssim_map, mu1, mu2, S11, S22, S12)`；反向入参顺序为 `grad_ssim_map, img1, img2, weight, mu1, mu2, S12, S11, S22, window_size`（绑定层内部重排为 arch22 aclnn 的 `mu1, mu2, S11, S22, S12` 顺序），由 Python 层封装为上述统一 API，但不支持 `mask`（传 `mask` 抛 `ValueError`）。`weight` 为 `gauss_splat.ops.fused_ssim.make_ssim_weight(window_size, sigma)` 构造的长度 16 高斯窗。`grad_score` 入口仅要求 numel==1，绑定层接受 0 维或 `[1,1]` 等任意单元素形状并在调用前 reshape 为 `(1,)`（直接调用 aclnn 时要求 shape 严格为 `(1,)`）。

---

### 10. color_exposure

**功能**: 高斯球颜色曝光处理。对逐高斯颜色施加可学习的曝光仿射变换（12 参数），支持全局曝光与网格曝光两种模式，并按 `cnt` 过滤无效高斯。

**位置**: `gauss_splat.color_exposure`

**参数**:

- `colors` (Tensor): 高斯球颜色，形状 (B, C, 3, N)，float32；B 为 batch，C 为每 batch 的相机数，N 为每相机的高斯容量
- `means2d` (Tensor): 高斯球投影后的平面坐标，形状 (B, C, 2, N)，float32（仅网格曝光模式参与计算）
- `exposure` (Tensor): 曝光参数，float32；全局曝光 [12] / (3, 4) / (1, 1, 1, 12)，网格曝光 [W, H, D, 12] / [W, H, D, 3, 4]（各维 ≥ 2，且 W·H·D ≤ 2048，即最大 16×16×8）
- `cnt` (Tensor): 逐 (batch, camera) 的有效高斯计数，形状 (B, C)，int32；来自上游投影 / 过滤算子，仅每相机前 `cnt[b, c]` 个高斯参与计算，其余位置输出 0
- `width` (int): 渲染图像宽度
- `height` (int): 渲染图像高度
- `clamp` (bool): 是否对输出钳制到0, 默认值: True
- `calc_exp_grad` (bool): 是否算曝光矩阵的梯度, 默认值: True

**返回值**:

- `output` (Tensor): 转换后的高斯球颜色，形状 (B, C, 3, N)，float32；`n >= cnt[b, c]` 的位置为 0

---

### 11. densify_split（A5）

**功能**: 3D Gaussian Splatting 自适应密度控制（ADC）融合算子。按 `clone_mask` / `split_mask` 一次完成 mask 统计与压缩、clone 复制、普通/长轴 split 子代几何计算及属性散布。

**位置**: `gauss_splat.gsplat_c.densify_split`（仅 A5/arch35 构建注册，A2/A3 不提供）

**参数**:

- `means` (Tensor): 父高斯均值，形状 `(3, N)`，float32
- `quats` (Tensor): 父高斯四元数，形状 `(4, N)`，float32，kernel 内部归一化
- `raw_scales` (Tensor): 原始 log 尺度，形状 `(3, N)`，float32，clone 直拷
- `raw_opacity` (Tensor): 原始 opacity logit，形状 `(N, 1)`，float32，clone 的 `oo` 输出该值
- `scales` (Tensor): 激活后的尺度 `exp(raw_scales)`，形状 `(3, N)`，float32
- `opacity` (Tensor): split 子代 opacity 基数，形状 `(N, 1)`，float32；普通 split 原样输出，长轴 split 输出 `0.6 * opacity`
- `dc` (Tensor): 0 阶特征，形状 `(kdc, 3, N)`，float32；`kdc=0` 时传空形状张量视图
- `sh` (Tensor): 高阶球谐特征，形状 `(ksh, 3, N)`，float32
- `features_do` (Tensor): 待优化特征，形状 `(kdo, 1, N)`，float32
- `ro` (Tensor): 只读特征，形状 `(kro, 1, N)`，float32
- `clone_mask` (Tensor): clone 掩码，形状 `(N)`，uint8
- `split_mask` (Tensor): split 掩码，形状 `(N)`，uint8，建议与 `clone_mask` 互斥
- `noise` (Tensor): 标准正态噪声，形状 `(3, 2 * splits)`（普通 split）或 `(3, 0)`（长轴 split），float32；列序为 `dim * sampleCols + child * splits + rank`
- `clones` (int): clone 个数，需与 `clone_mask` 非零元素数一致
- `splits` (int): split 父代个数，需与 `split_mask` 非零元素数一致
- `long_axis` (int): 0=普通 split，1=长轴 split
- `edc` (int): 长轴 split 的 EDC 尺度策略开关，0=关闭，1=开启

**返回值**:

- `(om, oq, os, oo, odc, osh, odo, oro)` (tuple[Tensor]): 新增高斯属性，形状依次为 `(3, M)`、`(4, M)`、`(3, M)`、`(M, 1)`、`(kdc, 3, M)`、`(ksh, 3, M)`、`(kdo, 1, M)`、`(kro, 1, M)`，其中 `M = clones + 2 * splits`；输出顺序为 clone 段 → split child0 段 → split child1 段，段内按源索引升序

**说明**: 输入/输出均为 channel-first 布局的连续张量；`n/m/k*/sampleCols/blocks` 由绑定从张量 shape 推导。训练侧 `split()` / `duplicate()` 适配由调用方实现；完整参数约束、属性与调用示例见 [aclnnDensifySplit](kernels/aclnnDensifySplit.md)。

---

### 12. quat_to_rotmat

**功能**: 将四元数转换为 3×3 旋转矩阵（仅 A5 / arch35 支持），支持自动求导。采用 channel-first 布局，`quat` 通道顺序为 wxyz；退化输入（`norm_sq < 1e-7`）正向输出单位矩阵、反向输出全 0。

**位置**: `gauss_splat.quat_to_rotmat`；底层接口为 `gauss_splat.gsplat_c.quat_to_rotmat_fwd` 与 `gauss_splat.gsplat_c.quat_to_rotmat_bwd`

**参数**:

- `quat` (Tensor): 原始（未归一化）四元数，形状 (B, 4, N)，float32，NPU 连续张量；通道 `c=0..3` 依次为 (w, x, y, z)
- 反向输入 `v_rotmat` (Tensor): 旋转矩阵的上游梯度，形状 (B, 3, 3, N)，float32，NPU 连续张量；由 autograd 自动传入，直接调用 `gauss_splat.gsplat_c.quat_to_rotmat_bwd(quat, v_rotmat)` 时显式传入

**返回值**:

- `rotmat` (Tensor): 旋转矩阵，形状 (B, 3, 3, N)，float32；`rotmat[b, i, j, n] = R[i][j]`
- 反向输出 `v_quat` (Tensor): 四元数梯度，形状 (B, 4, N)，float32，通道顺序 wxyz

**约束**:

- 仅支持 Ascend 950PR/Ascend 950DT（arch35），其他产品不支持
- 仅支持 float32、ND 连续张量；不支持空 tensor；B≥1、N≥1，B·N≤2^31−1；同一接口内各参数的 B、N 必须一致
- 退化语义：当 `norm_sq = w²+x²+y²+z² < 1e-7`（FP32 严格小于）时，正向逐位输出单位矩阵（对角 1.0、其余 +0.0），反向逐位输出全 +0.0（退化分支优先于 NaN/Inf 传播）
- 输入含 NaN/Inf 时按 IEEE 浮点规则传播，不做特殊处理（退化分支除外）
- autograd 支持：`quat_to_rotmat` 为 `torch.autograd.Function` 封装，前向调用 `quat_to_rotmat_fwd` 并保存原始 `quat`，反向调用 `quat_to_rotmat_bwd`；非连续输入会自动转为连续
- 底层 aclnn 接口详情见 [aclnnQuatToRotmatFwd](kernels/aclnnQuatToRotmatFwd.md) 与 [aclnnQuatToRotmatBwd](kernels/aclnnQuatToRotmatBwd.md)

**示例**:

```python
import torch
import gauss_splat

quat = torch.randn(2, 4, 17, device="npu", dtype=torch.float32, requires_grad=True)
rotmat = gauss_splat.quat_to_rotmat(quat)   # (2, 3, 3, 17)
rotmat.sum().backward()
print(rotmat.shape, quat.grad.shape)        # (2, 3, 3, 17), (2, 4, 17)
```

### 12. densify_split（A5）

**功能**: 3D Gaussian Splatting 自适应密度控制（ADC）融合算子。按 `clone_mask` / `split_mask` 一次完成 mask 统计与压缩、clone 复制、普通/长轴 split 子代几何计算及属性散布。

**位置**: `gauss_splat.gsplat_c.densify_split`（仅 A5/arch35 构建注册，A2/A3 不提供）

**参数**:

- `means` (Tensor): 父高斯均值，形状 `(3, N)`，float32
- `quats` (Tensor): 父高斯四元数，形状 `(4, N)`，float32，kernel 内部归一化
- `raw_scales` (Tensor): 原始 log 尺度，形状 `(3, N)`，float32，clone 直拷
- `raw_opacity` (Tensor): 原始 opacity logit，形状 `(N, 1)`，float32，clone 的 `oo` 输出该值
- `scales` (Tensor): 激活后的尺度 `exp(raw_scales)`，形状 `(3, N)`，float32
- `opacity` (Tensor): split 子代 opacity 基数，形状 `(N, 1)`，float32；普通 split 原样输出，长轴 split 输出 `0.6 * opacity`
- `dc` (Tensor): 0 阶特征，形状 `(kdc, 3, N)`，float32；`kdc=0` 时传空形状张量视图
- `sh` (Tensor): 高阶球谐特征，形状 `(ksh, 3, N)`，float32
- `features_do` (Tensor): 待优化特征，形状 `(kdo, 1, N)`，float32
- `ro` (Tensor): 只读特征，形状 `(kro, 1, N)`，float32
- `clone_mask` (Tensor): clone 掩码，形状 `(N)`，uint8
- `split_mask` (Tensor): split 掩码，形状 `(N)`，uint8，建议与 `clone_mask` 互斥
- `noise` (Tensor): 标准正态噪声，形状 `(3, 2 * splits)`（普通 split）或 `(3, 0)`（长轴 split），float32；列序为 `dim * sampleCols + child * splits + rank`
- `clones` (int): clone 个数，需与 `clone_mask` 非零元素数一致
- `splits` (int): split 父代个数，需与 `split_mask` 非零元素数一致
- `long_axis` (int): 0=普通 split，1=长轴 split
- `edc` (int): 长轴 split 的 EDC 尺度策略开关，0=关闭，1=开启

**返回值**:

- `(om, oq, os, oo, odc, osh, odo, oro)` (tuple[Tensor]): 新增高斯属性，形状依次为 `(3, M)`、`(4, M)`、`(3, M)`、`(M, 1)`、`(kdc, 3, M)`、`(ksh, 3, M)`、`(kdo, 1, M)`、`(kro, 1, M)`，其中 `M = clones + 2 * splits`；输出顺序为 clone 段 → split child0 段 → split child1 段，段内按源索引升序

**说明**: 输入/输出均为 channel-first 布局的连续张量；`n/m/k*/sampleCols/blocks` 由绑定从张量 shape 推导。训练侧 `split()` / `duplicate()` 适配由调用方实现；完整参数约束、属性与调用示例见 [aclnnDensifySplit](kernels/aclnnDensifySplit.md)。

---

## 数据类型说明

### 张量设备要求

算子输入通常位于 NPU。`get_render_schedule_cpp` 例外：批量输入必须是 int64 CPU 张量，调用方可再将返回的调度结果移至 NPU。

### 数据格式

- **位置坐标**: 世界坐标系下的3D坐标 (x, y, z)
- **四元数**: 用于表示旋转的四元数 (w, x, y, z)
- **缩放**: log空间的缩放因子，渲染时通过`torch.exp(scales)`转换
- **不透明度**: logit形式，渲染时通过`torch.sigmoid(opacities)`转换
- **球谐系数**: 当 `splats["is_channel_first"]=True` 时，Rasterizer 的 `splats["sh"]` 形状为 (K, 3, N)；默认 N-first 时为 (N, K, 3)。K 为系数数量。独立的 `spherical_harmonics` 接口固定使用 `dirs` (B, 3, N)、`coeffs` (B, K, 3, N) 布局。

### 相机模型

支持三种相机模型：

- **pinhole**: 针孔相机模型
- **ortho**: 正交投影
- **fisheye**: 鱼眼镜头

### 渲染模式

`render_mode` 接受 "RGB"、"D"、"ED"、"RGB+D" 和 "RGB+ED"。当前 `Rasterizer` 只检查该标识是否合法，所有标识均使用相同的颜色与深度计算路径，并返回 `(render_colors, render_depth, info)`。

该参数当前不提供仅颜色、仅深度或单独的 `ED` 计算分支。需要单个输出时，应选择对应的返回张量；不能依靠模式标识省略另一输出的计算。

---

## 完整渲染流水线示例

```python
import torch
import gauss_splat

# 1. 初始化光栅化器
rasterizer = gauss_splat.Rasterizer()

# 2. 准备高斯点云数据
N = 10000  # 高斯点数量
splats = {
    "means": torch.randn(3, N, device='npu:0'),           # 位置
    "quats": torch.randn(4, N, device='npu:0'),           # 四元数
    "scales": torch.randn(3, N, device='npu:0'),          # 缩放（log空间）
    "opacities": torch.randn(N, device='npu:0'),          # 不透明度（logits）
    "sh": torch.randn(16, 3, N, device='npu:0'),          # 0至3阶球谐系数
    "is_channel_first": True,                             # channel-first（推荐，省去内部转换）
}

# 3. 准备相机参数
C = 1  # 相机数量
camtoworlds = torch.eye(4, device='npu:0').unsqueeze(0).expand(C, -1, -1)
Ks = torch.tensor([
    [500.0, 0.0, 960.0],
    [0.0, 500.0, 540.0],
    [0.0, 0.0, 1.0]
], device='npu:0').unsqueeze(0).expand(C, -1, -1)

# 4. 渲染
render_colors, render_depths, info = rasterizer.rasterization(
    cam=(camtoworlds, Ks, "RGB"),
    size=(1920, 1080),
    tile_size=32,
    active_sh_degree=3,
    splats=splats,
    camera_model="pinhole"
)

print(f"渲染颜色形状: {render_colors.shape}")  # (1, 1080, 1920, 3)
print(f"渲染深度形状: {render_depths.shape}")  # (1, 1080, 1920, 1)
```

---

## 版本信息

- 版权所有 © 2026 华为技术有限公司
- 许可证: CANN Open Software License Agreement Version 2.0

---
