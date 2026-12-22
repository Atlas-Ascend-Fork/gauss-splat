# aclnnQuatToRotmatFwd

[📄 查看源码 (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/quat_to_rotmat_fwd/op_kernel/arch35/quat_to_rotmat_fwd.cpp)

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

- 接口功能：`quat_to_rotmat_fwd` 对三维高斯泼溅（3D Gaussian Splatting）中的每个四元数做安全归一化（safe normalize），再转换为 3×3 旋转矩阵。输入 `quat` 为 channel-first 布局，shape 为 `(B, 4, N)`，输出 `rotmat`（形参名 `out`）的 shape 为 `(B, 3, 3, N)`。配套反向接口见 [aclnnQuatToRotmatBwd](aclnnQuatToRotmatBwd.md)。
- 通道与布局约定：
  - `quat[b,c,n]` 的通道 `c=0,1,2,3` 依次为四元数的 $w,x,y,z$ 分量（wxyz 顺序），对应公式中的 $q=(w,x,y,z)$。
  - `out[b,i,j,n]`（`i,j=0,1,2`）为旋转矩阵第 $i$ 行第 $j$ 列元素 $R_{ij}$，满足 $R\cdot v$ 作用于列向量 $v$。
- 计算公式：
  - 步骤 1：安全归一化。记 $norm\_sq = w^2+x^2+y^2+z^2$，$\varepsilon = 10^{-7}$（FP32 常量，严格小于判定）：

    $$
    (\hat w,\hat x,\hat y,\hat z)=
    \begin{cases}
    (1,0,0,0), & norm\_sq < \varepsilon\\[4pt]
    (w,x,y,z)\cdot inv\_s,\ \ inv\_s=1/\sqrt{norm\_sq}, & \text{其他}
    \end{cases}
    $$

  - 步骤 2：由归一化四元数构造旋转矩阵：

    $$
    \begin{aligned}
    R_{00} &= 1-2(\hat y^2+\hat z^2), & R_{01} &= 2(\hat x\hat y-\hat w\hat z), & R_{02} &= 2(\hat x\hat z+\hat w\hat y)\\
    R_{10} &= 2(\hat x\hat y+\hat w\hat z), & R_{11} &= 1-2(\hat x^2+\hat z^2), & R_{12} &= 2(\hat y\hat z-\hat w\hat x)\\
    R_{20} &= 2(\hat x\hat z-\hat w\hat y), & R_{21} &= 2(\hat y\hat z+\hat w\hat x), & R_{22} &= 1-2(\hat x^2+\hat y^2)
    \end{aligned}
    $$

- 退化语义：当 $norm\_sq < 10^{-7}$ 时，归一化四元数取 $(1,0,0,0)$，输出精确为单位矩阵（对角为 `1.0`、其余为 `+0.0`）。
- 计算示例：`B=1,N=1`，`quat=[0.5,0.5,0.5,0.5]`（wxyz，模长为1），则 `out` 的 9 个平面元素按 `R00,R01,R02,R10,R11,R12,R20,R21,R22` 顺序依次为 `[0,0,1, 1,0,0, 0,1,0]`；若 `quat=[0,0,0,0]`，则 9 个元素依次为 `[1,0,0, 0,1,0, 0,0,1]`。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnQuatToRotmatFwdGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnQuatToRotmatFwd"接口执行计算。

```Cpp
aclnnStatus aclnnQuatToRotmatFwdGetWorkspaceSize(
    const aclTensor *quat,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
```

```Cpp
aclnnStatus aclnnQuatToRotmatFwd(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnQuatToRotmatFwdGetWorkspaceSize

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
      <td>quat</td>
      <td>输入</td>
      <td>原始四元数，对应计算公式中的 $q=(w,x,y,z)$，通道 `c=0..3` 依次为 $w,x,y,z$。</td>
      <td>不支持空tensor。通道顺序为 $(w,x,y,z)$（实部在前）；算子内部做安全归一化，调用方无需预先归一化。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 4, N)，第二维必须为4，B≥1，N≥1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>旋转矩阵输出（形参名 `out`，语义对应 rotmat），`out[b,i,j,n]` 对应 $R_{ij}$。</td>
      <td>不支持空tensor。第二、三维必须为3，B、N与 `quat` 一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 3, 3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>本接口无用户workspace，返回值仅包含系统workspace。</td>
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
                <td>ACLNN_SUCCESS</td>
                <td>0</td>
                <td>参数校验通过，接口返回成功。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_NULLPTR</td>
                <td>161001</td>
                <td>quat、out、workspaceSize或executor为空指针。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>quat或out的数据类型不是FLOAT，或数据格式不是ND。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>quat的维度不是3，或第二维不为4；B或N为0（空tensor）；B·N大于2^31-1。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>out的维度不是4，或第二维、第三维不为3，或B、N与quat不一致（输出描述符shape与由输入推导的shape不匹配）。</td>
            </tr>
        </tbody>
    </table>

## aclnnQuatToRotmatFwd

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnQuatToRotmatFwdGetWorkspaceSize获取。</td>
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

- 产品支持：仅支持 Ascend 950PR/Ascend 950DT（arch35）；其他产品不支持。
- 数据类型：`quat`、`out` 均为 FLOAT（仅支持 FP32，不支持 FLOAT16、BFLOAT16）；数据格式均为 ND。
- 内存布局：所有参数必须为连续Tensor，不支持非连续Tensor；不支持空tensor。
- 参数Shape：`quat` 为 (B, 4, N)（第二维固定为4）；`out` 为 (B, 3, 3, N)（第二、三维固定为3）；B≥1、N≥1，且 `quat` 与 `out` 的 B、N 必须一致；B·N 不超过 2^31-1。
- 通道与布局约定：`quat` 的分量顺序为 $(w, x, y, z)$（实部在前）；`out[b,i,j,n]` 为旋转矩阵第 $i$ 行第 $j$ 列元素，满足 $R\cdot v$ 作用于列向量 $v$。
- 退化输入：当 $norm\_sq=w^2+x^2+y^2+z^2<10^{-7}$ 时，输出逐位为单位矩阵（对角为 `1.0`、其余为 `+0.0`）。
- 特殊值：输入含 NaN 或 Inf 时不做特殊处理，结果按 IEEE 浮点运算规则传播。
- 确定性与Batch一致性：默认确定性实现；各 `(b,n)` 样本独立计算，默认Batch一致性实现。

**维度变量说明：**

- B：批次大小，表示一次处理的数据批次数量。
- N：每批次中的高斯球数量。

## 调用示例

以下为两段式调用正向接口的简洁完整示例；完整可运行示例（含 CPU float64 golden 比对与退化/尾块用例）见 `operators/quat_to_rotmat/examples/test_aclnn_quat_to_rotmat.cpp`。

```cpp
#include "acl/acl.h"
#include "aclnn_quat_to_rotmat_fwd.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void CheckAcl(aclError ret, const char* what)
{
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed: %d\n", what, static_cast<int>(ret));
        std::exit(1);
    }
}

static void CheckAclnn(aclnnStatus ret, const char* what)
{
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed: %d\n", what, static_cast<int>(ret));
        std::exit(1);
    }
}

int main()
{
    const int64_t B = 2;
    const int64_t N = 17;
    const int64_t quatShape[] = {B, 4, N};
    const int64_t outShape[] = {B, 3, 3, N};
    const size_t quatBytes = static_cast<size_t>(B * 4 * N) * sizeof(float);
    const size_t outBytes = static_cast<size_t>(B * 3 * 3 * N) * sizeof(float);

    CheckAcl(aclInit(nullptr), "aclInit");
    CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

    std::vector<float> quatHost(static_cast<size_t>(B * 4 * N), 0.5f);
    void* quatDev = nullptr;
    void* outDev = nullptr;
    CheckAcl(aclrtMalloc(&quatDev, quatBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc quat");
    CheckAcl(aclrtMalloc(&outDev, outBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc out");
    CheckAcl(aclrtMemcpy(quatDev, quatBytes, quatHost.data(), quatBytes, ACL_MEMCPY_HOST_TO_DEVICE),
             "aclrtMemcpy H2D quat");

    const int64_t quatStrides[] = {4 * N, N, 1};
    const int64_t outStrides[] = {3 * 3 * N, 3 * N, N, 1};
    aclTensor* quat = aclCreateTensor(quatShape, 3, ACL_FLOAT, quatStrides, 0,
                                      ACL_FORMAT_ND, quatShape, 3, quatDev);
    aclTensor* out = aclCreateTensor(outShape, 4, ACL_FLOAT, outStrides, 0,
                                     ACL_FORMAT_ND, outShape, 4, outDev);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CheckAclnn(aclnnQuatToRotmatFwdGetWorkspaceSize(quat, out, &workspaceSize, &executor),
               "aclnnQuatToRotmatFwdGetWorkspaceSize");
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CheckAcl(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
    }
    CheckAclnn(aclnnQuatToRotmatFwd(workspace, workspaceSize, executor, stream), "aclnnQuatToRotmatFwd");
    CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    std::vector<float> outHost(static_cast<size_t>(B * 3 * 3 * N), 0.0f);
    CheckAcl(aclrtMemcpy(outHost.data(), outBytes, outDev, outBytes, ACL_MEMCPY_DEVICE_TO_HOST),
             "aclrtMemcpy D2H out");
    // quat=(0.5,0.5,0.5,0.5) 为单位四元数，R00=0, R01=0, R02=1
    std::printf("fwd out[0..2] = %.6f %.6f %.6f\n", outHost[0], outHost[1], outHost[2]);

    aclDestroyAclOpExecutor(executor);
    aclDestroyTensor(quat);
    aclDestroyTensor(out);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(quatDev);
    aclrtFree(outDev);
    CheckAcl(aclrtDestroyStream(stream), "aclrtDestroyStream");
    CheckAcl(aclrtResetDevice(0), "aclrtResetDevice");
    CheckAcl(aclFinalize(), "aclFinalize");
    return 0;
}
```
