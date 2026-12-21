# aclnnDensifySplit

[📄 查看源码 (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/densify_split/op_kernel/arch35/densify_split.cpp)

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| Ascend 950PR/Ascend 950DT                   |    √    |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 |    ×    |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 |    ×    |
| Atlas 200I/500 A2 推理产品                  |    ×    |
| Atlas 推理系列产品                          |    ×    |
| Atlas 训练系列产品                          |    ×    |

## 功能说明

- 接口功能：`densify_split` 是 3D Gaussian Splatting 自适应密度控制（Adaptive Density Control）的一体化算子。按 `cloneMask` / `splitMask` 一次完成块内 mask 统计与稳定排序、clone 复制、普通 split（`longAxis=0`）或长轴 split（`longAxis=1`）的子代几何计算，并将结果直接散布到最终 GM 位置。
- 适用场景：一次 kernel 完成 clone/split 掩码压缩、子代几何计算与属性散布；训练侧接入（如 `split()` / `duplicate()`）由调用方实现。
- 计算公式：

普通 split（`longAxis=0`）。对每个被分裂的父高斯，记归一化四元数 $q=(w,x,y,z)$ 对应的旋转矩阵为 $R(q)$，激活尺度为 $s\in\mathbb{R}^3$，两个子代各取独立噪声 $\varepsilon_0,\varepsilon_1\sim\mathcal{N}(0,1)^3$：

$$
\Delta_c = R(q)\,\big(s\odot\varepsilon_c\big),\quad
\mu_c = \mu + \Delta_c \quad(c=0,1)
$$

$$
s_c = \ln(0.625\cdot s),\qquad p_c = p
$$

其中 $p$ 为父代原始 opacity logit。输出顺序为 clone 段、child0 段、child1 段，段内按源索引升序。

长轴 split（`longAxis=1`）取 $s$ 的最大分量轴 $a$，令：

$$
\delta = s\odot e_a\cdot f,\qquad f = \begin{cases}1.5,& edc=1\\0.5,& edc=0\end{cases}
$$

两子代均值分别为 $\mu+\delta$、$\mu-\delta$；尺度按 `edc` 规则缩放后取对数；opacity 输出为输入 `opacity` 的 $0.6$ 倍。算子不改变 `opacity` 的数值口径，不做 sigmoid/logit 变换；普通 split 直接输出输入 `opacity`，长轴 split 输出 `0.6 * opacity`，是否传 raw logit 或激活值由调用方决定。

`edc` 对子代尺度的影响：

| `edc` | 最长轴子代尺度 | 其余两轴子代尺度 |
| :---: | :--- | :--- |
| 0 | `0.75 × s_max` | `0.75 × s_i` |
| 1 | `0.5 × s_max`（即 `(s_max/1.7)×0.85`） | `0.85 × s_i` |

clone 分支按源索引稳定升序把父代属性原样复制到输出（`means/rawScales/quats/features` 直拷；clone 的 `ooOut` 为 `rawOpacity`）。一次调用同时包含 clone 和 split 时，`ooOut` 的 clone 段保持 `rawOpacity`，split 段为普通 split 的 `opacity` 或长轴 split 的 `0.6 * opacity`，调用方需按段处理。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnDensifySplitGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnDensifySplit"接口执行计算。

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

- **参数说明：**

  <table style="width: 100%">
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>means</td>
      <td>输入</td>
      <td>父高斯均值。</td>
      <td>不支持空tensor。所有张量均为 channel-first 布局。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>quats</td>
      <td>输入</td>
      <td>父高斯四元数，kernel 内部归一化。</td>
      <td>不支持空tensor。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(4, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>rawScales</td>
      <td>输入</td>
      <td>原始 log 尺度，clone 直拷用。</td>
      <td>不支持空tensor。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>rawOpacity</td>
      <td>输入</td>
      <td>原始 opacity logit，clone 直拷用。</td>
      <td>不支持空tensor。clone 段的 ooOut 输出该值。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(N, 1)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>scales</td>
      <td>输入</td>
      <td>激活后尺度，split 几何计算用。</td>
      <td>不支持空tensor。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>opacity</td>
      <td>输入</td>
      <td>split 子代 opacity 基数。</td>
      <td>不支持空tensor。普通 split 原样输出，长轴 split 输出 ×0.6；算子不做 sigmoid/logit。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(N, 1)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dc</td>
      <td>输入</td>
      <td>0 阶特征。</td>
      <td>kdc=0 时传 (0, 3, N) 的空形状张量视图（如 sh[:0]），不能传 None。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kdc, 3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sh</td>
      <td>输入</td>
      <td>高阶球谐特征。</td>
      <td>ksh=0 时传 (0, 3, N) 的空形状张量视图，不能传 None。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(ksh, 3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>featuresDo</td>
      <td>输入</td>
      <td>待优化特征。</td>
      <td>kdo=0 时传 (0, 1, N) 的空形状张量视图（如 sh[:0, :1, :]），不能传 None。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kdo, 1, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>ro</td>
      <td>输入</td>
      <td>只读特征。</td>
      <td>kro=0 时传 (0, 1, N) 的空形状张量视图，不能传 None。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kro, 1, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cloneMask</td>
      <td>输入</td>
      <td>clone 掩码。</td>
      <td>非 0 视为 true；建议取 0/1 且与 splitMask 互斥。若为 bool mask，需先 mask.view(torch.uint8) 转为 UINT8。</td>
      <td>UINT8</td>
      <td>ND</td>
      <td>(N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>splitMask</td>
      <td>输入</td>
      <td>split 掩码。</td>
      <td>同 cloneMask；与 cloneMask 重叠时 clone 分支优先，不应依赖重叠输入。</td>
      <td>UINT8</td>
      <td>ND</td>
      <td>(N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>noise</td>
      <td>输入</td>
      <td>标准正态噪声。</td>
      <td>列序为 dim * sampleCols + child * splits + rank；普通 split 为 (3, 2*splits) 且需由调用方按标准正态生成，长轴 split 为 (3, 0)。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, sampleCols)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>n</td>
      <td>输入</td>
      <td>输入高斯数 N。</td>
      <td>正整数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>m</td>
      <td>输入</td>
      <td>输出新增高斯数 M。</td>
      <td>必须等于 clones + 2 * splits。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clones</td>
      <td>输入</td>
      <td>clone 个数。</td>
      <td>必须等于 cloneMask 的非零元素数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>splits</td>
      <td>输入</td>
      <td>split 父代个数。</td>
      <td>必须等于 splitMask 的非零元素数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kdc</td>
      <td>输入</td>
      <td>dc 第 0 维长度。</td>
      <td>非负整数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ksh</td>
      <td>输入</td>
      <td>sh 第 0 维长度。</td>
      <td>非负整数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kdo</td>
      <td>输入</td>
      <td>featuresDo 第 0 维长度。</td>
      <td>非负整数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kro</td>
      <td>输入</td>
      <td>ro 第 0 维长度。</td>
      <td>非负整数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fdc</td>
      <td>输入</td>
      <td>dc 展平后的通道数。</td>
      <td>必须等于 3 * kdc。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fsh</td>
      <td>输入</td>
      <td>sh 展平后的通道数。</td>
      <td>必须等于 3 * ksh。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fdo</td>
      <td>输入</td>
      <td>featuresDo 展平后的通道数。</td>
      <td>必须等于 kdo。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fro</td>
      <td>输入</td>
      <td>ro 展平后的通道数。</td>
      <td>必须等于 kro。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blocks</td>
      <td>输入</td>
      <td>分块数。</td>
      <td>必须等于 ceil(N / 896)。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>longAxis</td>
      <td>输入</td>
      <td>split 模式。</td>
      <td>0=普通 split，1=长轴 split。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>edc</td>
      <td>输入</td>
      <td>长轴 split 下的 EDC 尺度策略开关。</td>
      <td>0=关闭，1=开启；仅 longAxis=1 时生效。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sampleCols</td>
      <td>输入</td>
      <td>噪声列数。</td>
      <td>普通 split 必须为 2 * splits；长轴 split 必须为 0。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>omOut</td>
      <td>输出</td>
      <td>新增高斯均值。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>oqOut</td>
      <td>输出</td>
      <td>新增高斯四元数，直拷父代。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(4, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>osOut</td>
      <td>输出</td>
      <td>新增高斯 log 尺度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(3, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>ooOut</td>
      <td>输出</td>
      <td>新增高斯 opacity。</td>
      <td>clone 段为 rawOpacity，split 段为 opacity（长轴为 0.6 * opacity）。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(M, 1)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>odcOut</td>
      <td>输出</td>
      <td>新增高斯 0 阶特征。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kdc, 3, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>oshOut</td>
      <td>输出</td>
      <td>新增高斯高阶球谐特征。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(ksh, 3, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>odoOut</td>
      <td>输出</td>
      <td>新增高斯待优化特征。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kdo, 1, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>oroOut</td>
      <td>输出</td>
      <td>新增高斯只读特征。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(kro, 1, M)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>
- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="width: 100%">
        <thead>
            <th>返回值</th>
            <th>错误码</th>
            <th>描述</th>
        </thead>
        <tbody>
            <tr>
                <td>ACLNN_ERR_PARAM_NULLPTR</td>
                <td>161001</td>
                <td>如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>输入输出tensor的数据类型、数据格式或shape不在支持的范围内，或参数值/属性值不合法。</td>
            </tr>
        </tbody>
    </table>

## aclnnDensifySplit

- **参数说明：**

  <table style="width: 100%">
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnDensifySplitGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>
- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 仅提供 arch35（A5 / Ascend 950PR、Ascend 950DT）实现，A2/A3 不注册 `aclnnDensifySplit`；仅支持 FLOAT/UINT8、ND、连续张量，接口使用 channel-first 布局（`[D, N]` / `[K, C, N]` / `[N, 1]`），N-first 需调用方自行转换。
- `means`、`quats`、`rawScales`、`rawOpacity`、`scales`、`opacity`、`cloneMask`、`splitMask`、`noise`、`dc`、`sh`、`featuresDo`、`ro` 的 shape 必须符合上表；`M = clones + 2 * splits`，`blocks = ceil(N / 896)`，且 `N > 0`、`blocks > 0`。
- `clones` / `splits` 必须分别等于 `cloneMask` / `splitMask` 的非零元素数；算子只校验 `m = clones + 2 * splits`，不校验二者与 mask 的一致性，调用方需保证。
- `cloneMask` / `splitMask` 必须为 UINT8、连续、元素数为 `N`；kernel 按非 0 视为 true，不校验值域；`cloneMask` 与 `splitMask` 建议互斥，重叠时 clone 分支优先。若已有 bool mask，需用 `mask.view(torch.uint8)` 转换后传入。
- 零通道特征（`kdc/ksh/kdo/kro = 0`）必须传入 rank 符合要求的空形状张量视图（如 `sh[:0]`、`sh[:0, :1, :]`），不能传 `None`。
- `noise` 列序为 `dim * sampleCols + child * splits + rank`，其中 `dim∈[0,3)`、`child∈{0,1}`、`rank` 为该 split 父代在 split 稳定序列中的 0 基序号；普通 split 需由调用方按标准正态生成，长轴 split 传入 `(3, 0)`。
- 长轴 split / EDC 由调用方通过 `longAxis` / `edc` 显式传入；`revised_opacity` 不属于本算子参数。`opacity` 的数值口径由调用方决定，算子不做 sigmoid/logit。
- `densify_split` 的 Python 绑定内部从张量 shape 推导 `n/m/k*/sampleCols` 并完成 NPU/FP32/形状/计数校验，调用方只需传入张量与 `clones/splits/longAxis/edc`；C++ 绑定不合法入参直接报错。
- kernel 入口使用 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，跨核计数归约使用 `SyncAll<true>()`（host 设置 `BATCH_MODE_SCHEDULE` 调度模式）；`blockDim` 取 `min(AIV 核数, blocks)`，各 AIV 按连续均衡区间切分 `blocks`；SIMT 写 `counts`/`bases` 后使用 `asc_threadfence()`，跨核读取前由专用 1 线程 SIMT VF 对所需 128B 行执行 `asc_dcci_single` 失效本核 SIMT DCache，再以普通缓存读取。
- UB 预算：`2*(17+10)*896*4 + 2*2*896*4 = 203 KiB`；host tiling 申请 216 KiB。SIMT VF 线程数按阶段配置：`stage_masks`/`load_mask_geometry` 512、`scatter_mask_attributes` 1024、`publish_counts`/`prefix_block_counts` 128；循环按 `GetThreadNum` 自适应，数学结果与线程数无关。
- 输出顺序固定为 `clone 段 → split child0 段 → split child1 段`，段内按源索引升序（与 `torch.nonzero` 的稳定顺序一致）；输出只包含新增的高斯，未被选中的父代由调用方按原顺序拼接。

**维度变量说明：**

- N：输入高斯球数量。
- M：输出新增高斯球数量，等于 clones + 2 * splits。
- clones：clone 复制的父代数。
- splits：split 的父代数。
- kdc / ksh / kdo / kro：各特征张量第 0 维长度。
- sampleCols：噪声张量列数，普通 split 为 2 * splits，长轴 split 为 0。
- blocks：分块数，等于 ceil(N / 896)，kernel 的 BLOCK 固定为 896。

## 调用示例

见tests/ops/test_densify_split.py
