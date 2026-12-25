# aclnnFusedSsimForward

[📄 查看源码 (arch22)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/fused_ssim_forward/op_kernel/arch22/fused_ssim_forward.cpp) | [📄 查看源码 (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/fused_ssim_forward/op_kernel/arch35/fused_ssim_forward.cpp)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950PR/Ascend 950DT | √（arch35，本接口） |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √（arch22，`gauss_splat.fused_ssim` 不支持 mask） |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √（arch22，`gauss_splat.fused_ssim` 不支持 mask） |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

> 本文档描述 arch35（A5 / Ascend950PR）接口。`kernels/fused_ssim_forward/op_host/arch22/` 与 `op_kernel/arch22/` 目录保留 A2/A3 的 arch22 接口实现（`ssim_map + 5 个窗口矩`，aclnn 签名与本接口不同）。Python 层 `gauss_splat.ops.fused_ssim` 按架构分流：arch35 调用本接口（支持 `mask`）；arch22 通过该接口提供相同的标量接口，但**不支持 `mask`**（传 `mask` 会抛 `ValueError`），使用时不要传 `mask`。

## 功能说明

- 接口功能：`aclnnFusedSsimForward`计算两张图像的结构相似性（Structural Similarity，SSIM）前向结果。输入为图像`x`、`y`，一维高斯窗`weight`，可选的权重`mask`，以及属性`windowSize`。接口输出SSIM图的加权均值标量`score`与4张逐像素导数系数图`v_mu1`、`v_mu2`、`v_s12`、`v_s11`。命名含义：`v_mu1`为`s`对`mu1 = G(x)`（`x`的窗口均值）的导数系数；`v_mu2`为`s`对`mu2 = G(y)`（`y`的窗口均值）的导数系数；`v_s12`为`s`对`s12 = G(x·y)`（互相关）的导数系数；`v_s11`为`s`对`s11 = G(x²)`的导数系数（与`s22 = G(y²)`相同，实现中含公共因子2，即`2·∂s/∂s11 = 2·∂s/∂s22`）。四张导数图均已包含`mask`与归一化因子`D_safe`（`v_mu1 = (M/D_safe)·∂s/∂mu1`、`v_mu2 = (M/D_safe)·∂s/∂mu2`、`v_s12 = (M/D_safe)·∂s/∂s12`、`v_s11 = (M/D_safe)·2∂s/∂s11`，无`mask`时`M ≡ 1`、`D_safe = N = B×C×H×W`）。`v_mu1`、`v_mu2`、`v_s12`、`v_s11`供`aclnnFusedSsimBackward`直接复用，反向传播时无需重新计算窗口矩，无需再次读取`mask`，也无需再除以`D`；`score`不变。

- 接口调用规则：与`aclnnFusedSsimBackward`配套使用。前向输出的`v_mu1`、`v_mu2`、`v_s12`、`v_s11`应原样传入反向接口，且`weight`与`windowSize`保持一致。

- 计算公式：

  以$G(\cdot)$表示使用一维高斯窗$g[t] = weight[t]$（$t = 0,\dots,windowSize-1$，$r = windowSize // 2$）的零填充可分离高斯滤波：先水平、后垂直，每个$(b,c)$平面独立计算。

  $$
  H_F(h, w) = \sum_{t=0}^{K-1} g[t]\,F(h,\,w+t-r),\qquad G(F)(h,w) = \sum_{t=0}^{K-1} g[t]\,H_F(h+t-r,\,w)
  $$

  其中$K = windowSize$，图像边界外的$F$取0。5个窗口矩为：

  $$
  u = G(x),\quad v = G(y),\quad xx = G(x \odot x),\quad yy = G(y \odot y),\quad xy = G(x \odot y)
  $$

  其中$u = \mu_1 = G(x)$、$v = \mu_2 = G(y)$、$xx = s_{11} = G(x \odot x)$、$yy = s_{22} = G(y \odot y)$、$xy = s_{12} = G(x \odot y)$。

  记$C_1 = 10^{-4}$，$C_2 = 9\times10^{-4}$，逐像素SSIM图$s$为（方差不做截断，与3DGS原始实现一致）：

  $$
  A = 2uv + C_1,\quad B = 2(xy - uv) + C_2,\quad P = u^2 + v^2 + C_1,\quad Q = (xx - u^2) + (yy - v^2) + C_2
  $$

  $$
  s = \frac{A \cdot B}{P \cdot Q}
  $$

  逐像素导数系数（公共因子$h = 2/(P \cdot Q)$）：

  $$
  v_{\mathrm{mu1}} = h\,(v(B - A) - s\,u(Q - P)),\quad v_{\mathrm{mu2}} = h\,(u(B - A) - s\,v(Q - P)),\quad v_{\mathrm{s12}} = h\,A,\quad v_{\mathrm{s11}} = -h\,s\,P
  $$

  其中$v_{\mathrm{s11}}$即`s`对$s_{11} = G(x^2)$的导数系数；由于$s_{22} = G(y^2)$与$s_{11}$在公式中对称，实现中四张图共享公共因子2，即$2\partial s/\partial s_{11} = 2\partial s/\partial s_{22}$。

  记$M(p)$为广播到$[B, C, H, W]$的权重（aclnn输入要求`mask`固定为$[B, 1, H, W]$，同一批次内所有通道共享；未传入`mask`时$M \equiv 1$。Python接口`gauss_splat.fused_ssim`接受`HW`/`BHW`/`B1HW`三种形状，并在调用aclnn前归一化为$[B, 1, H, W]$）。归一化因子与输出为：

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

  未传入`mask`时$D_{safe} = B \times C \times H \times W$。`mask`中不满足$0 \le v \le 3.4028234663852886 \times 10^{38}$的值（负数、NaN、正负无穷）在计算中被置为0（不再统计无效值个数）。$D = 0$时$score = 0$，且四张导数图全为0。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnFusedSsimForwardGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnFusedSsimForward”接口执行计算。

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

- **参数说明：**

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
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x（const aclTensor*）</td>
      <td>输入</td>
      <td>第一张输入图像，对应公式中的x。</td>
      <td>不支持空Tensor。shape需要与y一致。元素个数不超过2^31-1，且image_height、image_width均不超过2^31-1-1024。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>y（const aclTensor*）</td>
      <td>输入</td>
      <td>第二张输入图像，对应公式中的y。</td>
      <td>不支持空Tensor。shape需要与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>weight（const aclTensor*）</td>
      <td>输入</td>
      <td>一维高斯窗，对应公式中的g[t]，零填充到固定长度16。</td>
      <td>不支持空Tensor。长度固定为16，前windowSize个元素参与计算，其余元素不参与计算。算子直接使用传入的系数，不做归一化。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1维（16,）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>mask（const aclTensor*）</td>
      <td>输入</td>
      <td>SSIM图的逐像素权重，对应公式中的M(p)。</td>
      <td>可选输入，传入空指针时表示不使用权重，此时D = batch_size × channel_num × image_height × image_width。不支持空Tensor。取值需非负且有限，允许分数权重；非有限值（NaN、±Inf）与负值不报错，计算时按0净化（不参与任何输出统计）。aclnn输入固定为4维(batch_size、1、image_height、image_width)，且batch_size、image_height、image_width需要与x一致。Python绑定`gauss_splat.fused_ssim`仍兼容(H, W)/(1, H, W)，由绑定层展开为[B,1,H,W]。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、1、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>windowSize（int64_t）</td>
      <td>输入</td>
      <td>一维高斯窗的有效长度，对应公式中的K。</td>
      <td>必选属性。取值为奇数，范围为[1, 15]。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>score（aclTensor*）</td>
      <td>输出</td>
      <td>SSIM图的加权均值标量，对应公式中的score = Σ(M·s)/D_safe。</td>
      <td>不支持空Tensor。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1维（1,）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_mu1（aclTensor*）</td>
      <td>输出</td>
      <td>逐像素导数系数图(M/D_safe)·∂s/∂mu1，其中mu1 = G(x)（x的窗口均值），供反向传播复用。</td>
      <td>不支持空Tensor。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_mu2（aclTensor*）</td>
      <td>输出</td>
      <td>逐像素导数系数图(M/D_safe)·∂s/∂mu2，其中mu2 = G(y)（y的窗口均值），供反向传播复用。</td>
      <td>不支持空Tensor。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_s12（aclTensor*）</td>
      <td>输出</td>
      <td>逐像素导数系数图(M/D_safe)·∂s/∂s12，其中s12 = G(x·y)（互相关），供反向传播复用。</td>
      <td>不支持空Tensor。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_s11（aclTensor*）</td>
      <td>输出</td>
      <td>逐像素导数系数图(M/D_safe)·2∂s/∂s11，其中s11 = G(x²)（与s22 = G(y²)相同，实现含公共因子2，即2·∂s/∂s11 = 2·∂s/∂s22），供反向传播复用。</td>
      <td>不支持空Tensor。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回算子执行器，包含了算子计算流程。</td>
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

  第一段接口完成入参校验，出现以下场景时报错（返回码口径按真实NPU实测修订）：

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>码值</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>x、y、weight、score、v_mu1、v_mu2、v_s12、v_s11任一为空指针。mask为可选输入，允许为空指针。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>x、y、weight、score、v_mu1、v_mu2、v_s12、v_s11任一的数据类型不是FLOAT，或数据格式不是ND（FRACTAL_NZ等改变内存布局的格式均属此类）。4维NCHW、NHWC格式（存储格式为ND）与ND的内存布局等价，接口按ND接受，不报错。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="6">561002</td>
      <td>x、y、v_mu1、v_mu2、v_s12、v_s11的shape不一致，或维度不是4维；score的shape不是(1,)。</td>
    </tr>
    <tr>
      <td>weight的shape不是(16,)。</td>
    </tr>
    <tr>
      <td>mask的维度不是4，或mask的shape不是(batch_size、1、image_height、image_width)（其中batch_size、image_height、image_width须与x一致，第1维须为1）。</td>
    </tr>
    <tr>
      <td>mask的数据类型不是FLOAT，或数据格式不是ND。mask为可选输入，通用层不校验其数据类型与格式，由算子tiling校验拒绝，返回561002（而非161002）。</td>
    </tr>
    <tr>
      <td>windowSize不是奇数，或不在[1, 15]范围内。</td>
    </tr>
    <tr>
      <td>x的元素个数超过2^31-1；或image_height、image_width任一超过2^31-1-1024（int32 tile几何余量）；或x、y、weight中任一维度为0（不支持空Tensor；仅部分tensor为空时进入该校验）。</td>
    </tr>
  </tbody>
  </table>

  以下场景第一段接口不报错，由第二段接口返回错误：

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>码值</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>第二段接口aclnnFusedSsimForward：直接以非连续的ND视图（如转置、广播、切片视图）作为输入时，第一段接口不校验连续性（tensor的strides不传入tiling），第二段接口执行返回161002（真实NPU实测）。Python/C++绑定层在调用前将输入转为连续，经绑定层调用不会出现该错误。</td>
    </tr>
  </tbody>
  </table>

  空Tensor场景：接口不支持空Tensor。仅部分tensor为空时第一段接口返回561002；全部4维张量（x、y及v_mu1、v_mu2、v_s12、v_s11）均为空时，因输出score固定为(1,)非空，第一段接口同样返回561002（真实NPU实测，不触发空Tensor快路径）。

## aclnnFusedSsimForward

- **参数说明：**

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnFusedSsimForwardGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>算子执行器，包含了算子计算流程。</td>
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

- 确定性说明：aclnnFusedSsimForward默认确定性实现。相同输入、相同shape、相同windowSize与mask模式下，各输出的累加顺序固定，结果逐位一致。
- Batch一致性说明：默认Batch一致性实现。v_mu1、v_mu2、v_s12、v_s11按(batch_size × channel_num)个平面独立计算，与批次内其他样本无关；score为整批的加权均值，按定义依赖批次内全部样本。
- 数据类型与格式：x、y、weight、mask、score、v_mu1、v_mu2、v_s12、v_s11的数据类型均为FLOAT，数据格式均为ND，不支持其他数据类型。4维NCHW、NHWC格式（存储格式为ND）与ND的内存布局等价，接口按ND接受。
- 连续性：全部输入输出tensor须在内存中连续，不支持下标非连续的tensor；非连续输入由调用方在调用前转为连续（Python/C++绑定层自动完成）。直接以两段式接口传入非连续的ND视图时，第一段接口不校验连续性，第二段接口执行返回161002（ACLNN_ERR_PARAM_INVALID）。
- shape约束：x、y、v_mu1、v_mu2、v_s12、v_s11的shape一致且为4维，各维不小于1；weight为长度16的1维tensor；score为长度1的1维tensor。不支持空Tensor：仅部分tensor为空时第一段接口返回561002；全部4维张量均为空时，因输出score固定为(1,)非空，第一段接口同样返回561002，不执行计算。
- mask形状与广播规则：aclnn接口要求`mask`固定为4维(batch_size, 1, image_height, image_width)，同一批次内所有通道共享同一权重，各批次使用各自的权重。Python接口`gauss_splat.fused_ssim`接受`HW`/`BHW`/`B1HW`三种mask形状，并在调用aclnn前归一化为4维(batch_size, 1, image_height, image_width)；图像输入接受`CHW`/`BCHW`，`CHW`在调用前归一化为`BCHW`。
- mask取值约束：取值需非负且有限，允许分数权重。负数、NaN、正负无穷不报错，在计算中被按0净化（不计入任何输出统计）。
- 归一化约束：v_mu1、v_mu2、v_s12、v_s11已包含`M/D_safe`归一化，D大于0时分母不做截断（`D_safe = D`）；D等于0时`D_safe = 1`且score为0、v_mu1、v_mu2、v_s12、v_s11全为0。
- windowSize约束：取值为奇数且范围[1, 15]；与aclnnFusedSsimBackward配套使用时，两者的windowSize与weight须一致。
- 规模约束：x的元素个数不超过2^31-1；image_height、image_width均不超过2^31-1-1024（int32 tile几何余量）；image_height、image_width不要求对齐，支持任意正整数（含1）。

**维度变量说明：**

- batch_size：批次大小，表示一次处理的图像批次数量。
- channel_num：图像通道数。
- image_height：图像高度。
- image_width：图像宽度。

## 调用示例

- C++ aclnn 两段式用例：见 `tests/kernels/test_fused_ssim_forward.cpp`
- Python 用例：见 `tests/ops/test_fused_ssim.py`（公开接口 `gauss_splat.fused_ssim`，见 [gauss_splat API 文档](../gauss_splat_api.md)）
