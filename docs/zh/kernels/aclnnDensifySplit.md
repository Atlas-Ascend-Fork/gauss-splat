# aclnnDensifySplit

[📄 查看源码 (arch35)](../../../kernels/densify_split/op_kernel/arch35/densify_split.cpp)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |
| Atlas 200I/500 A2 推理系列产品 | × |

> 仅提供 arch35（A5）实现；A2/A3 不注册 `aclnnDensifySplit`。本 PR 只交付算子与 C++ 注册/绑定，
> 不包含训练侧 `split()` / `duplicate()` 适配。kernel 入口使用 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`，
> 因为跨核计数归约依赖 `ALLVEC_READY/ALLVEC_WAIT`，该同步在 `KERNEL_TYPE_AIV_ONLY` 下不可用。

## 功能说明

- 接口功能：3D Gaussian Splatting 自适应密度控制（Adaptive Density Control）的一体化算子。
  按 `cloneMask` / `splitMask` 一次完成：块内 mask 统计与稳定排序、clone 复制、普通 split
  （`longAxis=0`）或长轴 split（`longAxis=1`）的子代几何计算，并把结果直接散布到最终 GM 位置。
- 适用场景：一次 kernel 完成 clone/split mask 压缩、子代几何与属性散布；训练侧接入（如
  `gauss_splat` 的 `split()` / `duplicate()`）由调用方单独实现。
- 计算公式：

普通 split（`longAxis=0`）。对每个被分裂的父高斯，记归一化四元数 $q=(w,x,y,z)$ 对应的旋转矩阵为
$R(q)$，激活尺度为 $s\in\mathbb{R}^3$，两个子代各取独立噪声
$\varepsilon_0,\varepsilon_1\sim\mathcal{N}(0,1)^3$：

$$
\Delta_c = R(q)\,\big(s\odot\varepsilon_c\big),\quad
\mu_c = \mu + \Delta_c \quad(c=0,1)
$$

$$
s_c = \ln(0.625\cdot s),\qquad p_c = p
$$

其中 $p$ 为父代原始 opacity logit。输出顺序为 clone 段、child0 段、child1 段，段内按源索引升序。

长轴 split（`longAxis=1`，由调用方显式开启）：
取 $s$ 的最大分量轴 $a$，令

$$
\delta = s\odot e_a\cdot f,\qquad f = \begin{cases}1.5,& edc=1\\0.5,& edc=0\end{cases}
$$

两子代均值分别为 $\mu+\delta$、$\mu-\delta$；尺度按 `edc` 规则缩放后取对数；opacity 输出为输入
`opacity` 的 $0.6$ 倍。算子不改变 `opacity` 的数值口径，不做 sigmoid/logit 变换；
普通 split 直接输出输入 `opacity`，长轴 split 输出 `0.6 * opacity`，是否传 raw logit 或激活值由调用方决定。

`edc` 对子代尺度的影响：

| `edc` | 最长轴子代尺度 | 其余两轴子代尺度 |
| :---: | :--- | :--- |
| 0 | `0.75 × s_max` | `0.75 × s_i` |
| 1 | `0.5 × s_max`（即 `(s_max/1.7)×0.85`） | `0.85 × s_i` |

clone 分支按源索引稳定升序把父代属性原样复制到输出（`means/rawScales/quats/features` 直拷；
clone 的 `oo` 为 `rawOpacity`）。一次调用同时包含 clone 和 split 时，`oo` 的 clone 段保持
`rawOpacity`，split 段为普通 split 的 `opacity` 或长轴 split 的 `0.6 * opacity`，调用方需按段处理。

## 函数原型

两段式接口：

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

## 参数说明

### 输入

| 参数名 | 描述 | 数据类型 | 格式 | shape |
| :--- | :--- | :--- | :--- | :--- |
| means | 父高斯均值 | FLOAT | ND | [3, N] |
| quats | 父高斯四元数（kernel 内部归一化） | FLOAT | ND | [4, N] |
| rawScales | 原始 log 尺度（clone 直拷用） | FLOAT | ND | [3, N] |
| rawOpacity | 原始 opacity logit（clone 直拷用；clone 的 `oo` 输出该值） | FLOAT | ND | [N, 1] |
| scales | 激活后尺度（split 几何用） | FLOAT | ND | [3, N] |
| opacity | split 子代 opacity 基数；普通 split 原样输出，长轴输出 ×0.6；算子不做 sigmoid/logit | FLOAT | ND | [N, 1] |
| dc | 0 阶特征 | FLOAT | ND | [kdc, 3, N] |
| sh | 高阶球谐特征 | FLOAT | ND | [ksh, 3, N] |
| featuresDo | 待优化特征 | FLOAT | ND | [kdo, 1, N] |
| ro | 只读特征 | FLOAT | ND | [kro, 1, N] |
| cloneMask | clone 掩码（建议 0/1，非 0 按 true） | UINT8 | ND | [N] |
| splitMask | split 掩码（建议 0/1，非 0 按 true） | UINT8 | ND | [N] |
| noise | 标准正态噪声，列序见“约束说明” | FLOAT | ND | [3, sampleCols] |

### 输出

| 参数名 | 描述 | 数据类型 | 格式 | shape |
| :--- | :--- | :--- | :--- | :--- |
| omOut / osOut | 新增高斯均值 / log 尺度 | FLOAT | ND | [3, M] |
| oqOut | 新增高斯四元数（直拷父代） | FLOAT | ND | [4, M] |
| ooOut | 新增高斯 opacity；clone 段=`rawOpacity`，split 段=`opacity`（长轴为 `0.6*opacity`） | FLOAT | ND | [M, 1] |
| odcOut / oshOut | 新增高斯特征 | FLOAT | ND | [kdc, 3, M] / [ksh, 3, M] |
| odoOut / oroOut | 新增高斯特征 | FLOAT | ND | [kdo, 1, M] / [kro, 1, M] |

`M = clones + 2 * splits`。输出顺序固定为 `clone 段 → split child0 段 → split child1 段`，
段内按源索引升序（与 `torch.nonzero` 的稳定顺序一致）。输出只包含“新增的高斯”，
未被选中的父代由调用方按原顺序拼接。

### 属性

| 属性 | 说明 |
| :--- | :--- |
| n / m | 输入高斯数 N / 输出新增数 M |
| clones / splits | clone 个数 / split 父代个数 |
| kdc / ksh / kdo / kro | 各特征张量第 0 维长度 |
| fdc / fsh / fdo / fro | 各特征张量展平后的通道数（`fdc=3*kdc`、`fsh=3*ksh`、`fdo=kdo`、`fro=kro`） |
| blocks | `ceil(n / 896)`，必须与 kernel 的 `BLOCK=896` 对齐 |
| longAxis | 1=长轴 split，0=普通 split |
| edc | 长轴 split 下的 EDC 尺度策略开关（仅 `longAxis=1` 有意义） |
| sampleCols | 噪声列数；普通 split 为 `2 * splits`，长轴 split 为 0 |

## 返回值

| 返回值 | 说明 |
| :--- | :--- |
| `ACLNN_SUCCESS` | 成功 |
| `ACLNN_ERR_PARAM_NULLPTR` | 入参空指针 |
| `ACLNN_ERR_PARAM_INVALID` | 参数非法（dtype/shape/属性不匹配等） |
| `ACLNN_ERR_INNER_INFERSHAPE_ERROR` | InferShape 失败 |
| `ACLNN_ERR_INNER_TILING_ERROR` | Tiling 失败 |

C++ 绑定会在进入 aclnn 前完成 NPU/FP32/形状/计数校验；不合法入参直接报错。

## 约束说明

- 仅支持 FP32、ND、连续张量；aclnn 接口与 C++ 绑定要求 channel-first 布局
  （`[D,N]` / `[K,C,N]` / `[N,1]`）；N-first 需调用方自行转换。
- 掩码由 C++ 绑定检查 NPU、UINT8、连续、元素数 `n`；不强制 rank 必须为 `[N]`，也不校验值域。
  kernel 按非 0 视为 true；`cloneMask` 与 `splitMask` 建议互斥，重叠时 clone 分支优先，
  不应依赖重叠输入。若已有 bool mask，请用 `mask.view(torch.uint8)` 传入，直接传 bool 会被拒绝。
- `n` 必须大于 0；`blocks` 必须等于 `ceil(n/896)`，因此 `n>0` 时 `blocks>0`；`m` 必须等于 `clones + 2*splits`。
- `clones` / `splits` 必须分别等于 `cloneMask` / `splitMask` 的非零元素数；绑定只校验
  `m=clones+2*splits`，不校验二者与 mask 的一致性。
- 零通道特征（`k*=0`）要求传入非空指针的空形状张量视图（如 `sh[:0]`、`sh[:0, :1, :]`），不能传 `None`。
- `noise` 列序为 `dim * sampleCols + child * splits + rank`，其中 `dim∈[0,3)`、`child∈{0,1}`，
  `rank` 为该 split 父代在 split 稳定序列中的 0 基序号。普通 split 需由调用方按标准正态生成。
- 长轴 split / EDC 由调用方通过 `longAxis` / `edc` 显式传入；`revised_opacity` 不属于本算子参数。
- kernel 使用跨核集合通信（`ALLVEC_READY/ALLVEC_WAIT`），必须以 mix 模式运行且 `blocks>0`。
- UB 预算：`2*(17+10)*896*4 + 2*2*896*4 = 203 KiB`；host tiling 申请 216 KiB。
- SIMT VF 线程数按阶段配置：`stage_masks`/`load_mask_geometry` 512、`scatter_mask_attributes` 1024、
  `publish_counts`/`prefix_block_counts` 128；循环按 `GetThreadNum` 自适应，数学结果与线程数无关。

## 调用示例

低层调用见 `gauss_splat/csrc/DensifySplit.cpp`；训练侧 `split()` / `duplicate()` 适配不在本 PR 范围。

普通 split（`longAxis=0`）：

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

Python 绑定内部从张量 shape 推导 `n/m/k*/sampleCols`，调用方不再传入。

长轴 split（`longAxis=1`）需传 `noise = torch.empty((3, 0))`；`opacity` 按调用方传入值
直接作为 split 基数，算子不做 sigmoid/logit。若传入 `raw_opacity`，输出 `oo` 的 split 段为
`0.6 * raw_opacity`；若传入 `sigmoid(raw_opacity)`，则输出为对应的激活值。

## 变更记录

| 版本 | 变更 |
| :--- | :--- |
| 1.0.0 | 由 easyasc-3dgs `kernels/a5/gaussian/densify_split.py` / `densify_compact.py` 生成 AscendC 实现；仅 arch35。 |
| 1.1.0 | 算子更名为 `aclnnDensifySplit`；SIMT 线程按阶段配置；补充入参校验。 |
| 1.2.0 | counts/bases 分离且 bases 128B 对齐；clone-only 跳过几何 VF；`densify_split` 绑定仅在 A5 构建注册。 |
