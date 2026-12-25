# aclnnFusedSsimBackward

[📄 查看源码 (arch22)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/fused_ssim_backward/op_kernel/arch22/fused_ssim_backward.cpp) | [📄 查看源码 (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/fused_ssim_backward/op_kernel/arch35/fused_ssim_backward.cpp)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950PR/Ascend 950DT | √（arch35，本接口） |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √（arch22，`gauss_splat.fused_ssim` 不支持 mask） |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √（arch22，`gauss_splat.fused_ssim` 不支持 mask） |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

> 本文档描述 arch35（A5 / Ascend950PR）接口：输入为前向保存的 `v_mu1/v_mu2/v_s12/v_s11` 四张导数系数图（已含 `M/D_safe` 归一化）与标量 `gradScore`，输出为 `dx/dy`。`kernels/fused_ssim_backward/op_host/arch22/` 与 `op_kernel/arch22/` 目录保留 A2/A3 的 arch22 接口实现（`grad_ssim_map + 5 个窗口矩`，aclnn 签名与本接口不同）。Python 层 `gauss_splat.ops.fused_ssim` 按架构分流：arch35 调用本接口（支持 `mask`）；arch22 把 `grad_score / N` 作为 `grad_ssim_map` 传入 arch22 反向算子，提供相同标量接口但**不支持 `mask`**（传 `mask` 会抛 `ValueError`）。

## 功能说明

- 接口功能：`aclnnFusedSsimBackward`计算SSIM加权均值标量对两张输入图像的梯度。接口复用`aclnnFusedSsimForward`输出的4张逐像素导数系数图`v_mu1`、`v_mu2`、`v_s12`、`v_s11`（已含`M/D_safe`归一化），结合图像`x`、`y`、一维高斯窗`weight`、上游标量梯度`gradScore`与属性`windowSize`，输出`dx`、`dy`。命名含义：`v_mu1`为`s`对`mu1 = G(x)`（`x`的窗口均值）的导数系数；`v_mu2`为`s`对`mu2 = G(y)`（`y`的窗口均值）的导数系数；`v_s12`为`s`对`s12 = G(x·y)`（互相关）的导数系数；`v_s11`为`s`对`s11 = G(x²)`的导数系数（与`s22 = G(y²)`相同，实现中含公共因子2，即`2·∂s/∂s11 = 2·∂s/∂s22`）。接口不重新计算窗口矩与SSIM中间量，不读取前向使用的`mask`，也不再执行`/D`除法。

- 接口调用规则：与`aclnnFusedSsimForward`配套使用。`v_mu1`、`v_mu2`、`v_s12`、`v_s11`须为前向接口的原样输出，`weight`与`windowSize`须与前向一致。

- 计算公式：

  以$G(\cdot)$表示使用一维高斯窗$g[t] = weight[t]$（$t = 0,\dots,windowSize-1$，$r = windowSize // 2$）的零填充可分离高斯滤波。高斯窗对称，因此其伴随（转置）等于自身，反向传播直接复用同一组系数：

  $$
  H_F(h, w) = \sum_{t=0}^{K-1} g[t]\,F(h,\,w+t-r),\qquad G(F)(h,w) = \sum_{t=0}^{K-1} g[t]\,H_F(h+t-r,\,w)
  $$

  其中$K = windowSize$，边界外的$F$取0。前向保存的导数图已含$M/D_{safe}$归一化（$D_{safe} = D>0 ? D : 1$，无`mask`时$D_{safe} = B \times C \times H \times W$）。记上游标量梯度为$grad$，则图像梯度为：

  $$
  dx = \bigl(G(v_{\mathrm{mu1}}) + Y \odot G(v_{\mathrm{s12}}) + X \odot G(v_{\mathrm{s11}})\bigr) \cdot grad,\qquad
  dy = \bigl(G(v_{\mathrm{mu2}}) + X \odot G(v_{\mathrm{s12}}) + Y \odot G(v_{\mathrm{s11}})\bigr) \cdot grad
  $$

  其中$X$、$Y$在输出像素位置逐元素参与计算。$D = 0$时前向输出的导数图全为0，因此$dx$、$dy$全为0。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnFusedSsimBackwardGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnFusedSsimBackward”接口执行计算。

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
      <td>前向计算的输入图像x，对应公式中的X。</td>
      <td>不支持空Tensor。须与前向计算的x一致。shape需要与y一致。元素个数不超过2^31-1，且image_height、image_width均不超过2^31-1-1024。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>y（const aclTensor*）</td>
      <td>输入</td>
      <td>前向计算的输入图像y，对应公式中的Y。</td>
      <td>不支持空Tensor。须与前向计算的y一致。shape需要与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>weight（const aclTensor*）</td>
      <td>输入</td>
      <td>一维高斯窗，对应公式中的g[t]，零填充到固定长度16。</td>
      <td>不支持空Tensor。须与前向计算传入的weight一致。长度固定为16，前windowSize个元素参与计算。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1维（16,）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_mu1（const aclTensor*）</td>
      <td>输入</td>
      <td>前向输出的逐像素导数系数图(M/D_safe)·∂s/∂mu1，其中mu1 = G(x)（x的窗口均值），对应公式中的v_mu1。</td>
      <td>不支持空Tensor。须为aclnnFusedSsimForward的原样输出。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_mu2（const aclTensor*）</td>
      <td>输入</td>
      <td>前向输出的逐像素导数系数图(M/D_safe)·∂s/∂mu2，其中mu2 = G(y)（y的窗口均值），对应公式中的v_mu2。</td>
      <td>不支持空Tensor。须为aclnnFusedSsimForward的原样输出。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_s12（const aclTensor*）</td>
      <td>输入</td>
      <td>前向输出的逐像素导数系数图(M/D_safe)·∂s/∂s12，其中s12 = G(x·y)（互相关），对应公式中的v_s12。</td>
      <td>不支持空Tensor。须为aclnnFusedSsimForward的原样输出。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>v_s11（const aclTensor*）</td>
      <td>输入</td>
      <td>前向输出的逐像素导数系数图(M/D_safe)·2∂s/∂s11，其中s11 = G(x²)（与s22 = G(y²)相同，实现含公共因子2，即2·∂s/∂s11 = 2·∂s/∂s22），对应公式中的v_s11。</td>
      <td>不支持空Tensor。须为aclnnFusedSsimForward的原样输出。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>gradScore（const aclTensor*）</td>
      <td>输入</td>
      <td>上游对SSIM加权均值标量的梯度，对应公式中的grad。</td>
      <td>不支持空Tensor。aclnn接口要求Device侧的1维(1,) tensor；Python/C++绑定层仅要求numel==1，接受0维或(1,1)等任意单元素形状并在调用前reshape为(1,)。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1维（1,）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>windowSize（int64_t）</td>
      <td>输入</td>
      <td>一维高斯窗的有效长度，对应公式中的K。</td>
      <td>必选属性。取值为奇数，范围为[1, 15]。须与前向计算一致。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dx（aclTensor*）</td>
      <td>输出</td>
      <td>x的梯度，对应公式中的dx。</td>
      <td>不支持空Tensor。shape与x一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4维（batch_size、channel_num、image_height、image_width）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dy（aclTensor*）</td>
      <td>输出</td>
      <td>y的梯度，对应公式中的dy。</td>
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
      <td>x、y、weight、v_mu1、v_mu2、v_s12、v_s11、gradScore、dx、dy任一为空指针。本接口没有可选输入。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>x、y、weight、v_mu1、v_mu2、v_s12、v_s11、gradScore、dx、dy任一的数据类型不是FLOAT，或数据格式不是ND（FRACTAL_NZ等改变内存布局的格式均属此类）。4维NCHW、NHWC格式（存储格式为ND）与ND的内存布局等价，接口按ND接受，不报错。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="4">561002</td>
      <td>x、y、v_mu1、v_mu2、v_s12、v_s11、dx、dy的shape不一致，或维度不是4维；weight的shape不是(16,)；直接调用aclnn时gradScore的维度不是1维或shape不是(1,)（numel为1但形状为(1,1)或0维均不支持；经Python/C++绑定层调用时接受0维或(1,1)等numel==1形状并reshape为(1,)）。</td>
    </tr>
    <tr>
      <td>windowSize不是奇数，或不在[1, 15]范围内。</td>
    </tr>
    <tr>
      <td>x的元素个数超过2^31-1；或image_height、image_width任一超过2^31-1-1024（int32 tile几何余量）。</td>
    </tr>
    <tr>
      <td>x、y、v_mu1、v_mu2、v_s12、v_s11、dx、dy中任一维度为0（不支持空Tensor；仅部分tensor为空时进入该校验）。</td>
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
      <td>第二段接口aclnnFusedSsimBackward：直接以非连续的ND视图（如转置、广播、切片视图）作为输入时，第一段接口不校验连续性（tensor的strides不传入tiling），第二段接口执行返回161002（ACLNN_ERR_PARAM_INVALID，真实NPU实测）。Python/C++绑定层在调用前将输入转为连续，经绑定层调用不会出现该错误。</td>
    </tr>
  </tbody>
  </table>

  以下场景接口直接返回成功，不执行tiling校验与计算：全部4维张量（x、y、v_mu1、v_mu2、v_s12、v_s11、dx、dy）均为空Tensor（任一维度为0）时，接口按空Tensor快路径直接返回。

## aclnnFusedSsimBackward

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnFusedSsimBackwardGetWorkspaceSize获取。</td>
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

- 确定性说明：aclnnFusedSsimBackward默认确定性实现。各输出像素独立计算，不涉及跨核累加，相同输入的结果逐位一致。
- Batch一致性说明：默认Batch一致性实现。dx、dy按(batch_size × channel_num)个平面独立计算，与批次内其他样本无关。
- 数据类型与格式：x、y、weight、v_mu1、v_mu2、v_s12、v_s11、gradScore、dx、dy的数据类型均为FLOAT，数据格式均为ND，不支持其他数据类型。4维NCHW、NHWC格式（存储格式为ND）与ND的内存布局等价，接口按ND接受。
- 连续性：全部输入输出tensor须在内存中连续，不支持下标非连续的tensor；非连续输入由调用方在调用前转为连续（Python/C++绑定层自动完成）。直接以两段式接口传入非连续的ND视图时，第一段接口不校验连续性，第二段接口执行返回161002（ACLNN_ERR_PARAM_INVALID）。
- shape约束：x、y、v_mu1、v_mu2、v_s12、v_s11、dx、dy的shape一致且为4维，各维不小于1；weight为长度16的1维tensor；直接调用aclnn时gradScore为shape严格等于(1,)的1维tensor（numel为1但形状为(1,1)或0维时返回561002）；经Python/C++绑定层调用时入口仅要求numel==1，接受0维或(1,1)等单元素形状，并在调用前reshape为(1,)（autograd传入的0维grad_out即走此路径）。不支持空Tensor：仅部分tensor为空时第一段接口返回561002；全部4维张量均为空时接口按空Tensor快路径直接返回成功，不执行计算。
- 配套约束：v_mu1、v_mu2、v_s12、v_s11须为aclnnFusedSsimForward的原样输出，不得修改；weight与windowSize须与前向计算一致。接口无法检测上述一致性，不一致时结果无定义。
- 归一化约束：v_mu1、v_mu2、v_s12、v_s11已在前向乘过`M/D_safe`归一化；反向不再除以D，直接以`gradScore`整体缩放。D等于0时前向导数图全为0，因此dx、dy全为0。前向`mask`中的负值与非有限值（NaN、±Inf）不报错、按0净化，反向不读取`mask`。
- windowSize约束：取值为奇数且范围[1, 15]。
- 规模约束：x的元素个数不超过2^31-1；image_height、image_width均不超过2^31-1-1024（int32 tile几何余量）；image_height、image_width不要求对齐，支持任意正整数（含1）。

**维度变量说明：**

- batch_size：批次大小，表示一次处理的图像批次数量。
- channel_num：图像通道数。
- image_height：图像高度。
- image_width：图像宽度。

## 调用示例

- C++ aclnn 两段式用例：见 `tests/kernels/test_fused_ssim_backward.cpp`
- Python 用例：见 `tests/ops/test_fused_ssim_backward.py`（公开接口 `gauss_splat.fused_ssim`，见 [gauss_splat API 文档](../gauss_splat_api.md)）
