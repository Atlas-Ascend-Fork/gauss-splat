# aclnnQuatToRotmatBwd

[📄 查看源码 (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/quat_to_rotmat_bwd/op_kernel/arch35/quat_to_rotmat_bwd.cpp)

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

- 接口功能：`quat_to_rotmat_bwd` 是 [aclnnQuatToRotmatFwd](aclnnQuatToRotmatFwd.md) 的反向接口，根据前向输入 `quat` 与上游梯度 `v_rotmat`（对应前向输出 `rotmat`）计算 `v_quat`（对应 `quat`），梯度链式穿过安全归一化（safe normalize）。输入 `quat` 为 channel-first 布局，shape 为 `(B, 4, N)`；`v_rotmat` 的 shape 为 `(B, 3, 3, N)`；输出 `v_quat`（形参名 `out`）的 shape 为 `(B, 4, N)`。
- 通道与布局约定：
  - `quat[b,c,n]` 的通道 `c=0,1,2,3` 依次为四元数的 $w,x,y,z$ 分量（wxyz 顺序），对应公式中的 $q=(w,x,y,z)$。
  - `v_rotmat[b,i,j,n]`（`i,j=0,1,2`）为上游梯度 $\partial L/\partial R_{ij}$，对应公式中的 $G_{ij}$。
  - `out[b,c,n]` 为四元数梯度 $\partial L/\partial q_c$，对应公式中的 $v\_quat$，通道顺序为 wxyz。
- 计算公式：记 $norm\_sq = w^2+x^2+y^2+z^2$，$\varepsilon = 10^{-7}$（FP32 常量，严格小于判定）：

  - 若 $norm\_sq < \varepsilon$，则 $v\_quat=(0,0,0,0)$（逐位 `+0.0`，退化分支优先于 NaN/Inf 传播）。
  - 否则先求对归一化四元数的梯度 $g=(g_w,g_x,g_y,g_z)$，其中 $\hat q = q\cdot inv\_s$、$inv\_s = 1/\sqrt{norm\_sq}$：

    $$
    \begin{aligned}
    g_w &= 2\,[\hat x(G_{21}-G_{12})+\hat y(G_{02}-G_{20})+\hat z(G_{10}-G_{01})]\\
    g_x &= 2\,[\hat y(G_{01}+G_{10})+\hat z(G_{02}+G_{20})-2\hat x(G_{11}+G_{22})+\hat w(G_{21}-G_{12})]\\
    g_y &= 2\,[\hat x(G_{01}+G_{10})+\hat z(G_{12}+G_{21})-2\hat y(G_{00}+G_{22})+\hat w(G_{02}-G_{20})]\\
    g_z &= 2\,[\hat x(G_{02}+G_{20})+\hat y(G_{12}+G_{21})-2\hat z(G_{00}+G_{11})+\hat w(G_{10}-G_{01})]
    \end{aligned}
    $$

  - 再链式穿过归一化（$q\cdot g = w\,g_w+x\,g_x+y\,g_y+z\,g_z$，$inv\_s=1/\sqrt{norm\_sq}$）：

    $$
    v\_quat_k = g_k\cdot inv\_s - q_k\cdot(q\cdot g)\cdot inv\_s^3,\qquad k\in\{w,x,y,z\}
    $$

- 退化语义：当 $norm\_sq < 10^{-7}$ 时，输出 `v_quat` 四个通道逐位为 `+0.0`，与 `v_rotmat` 取值无关。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnQuatToRotmatBwdGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnQuatToRotmatBwd"接口执行计算。

```Cpp
aclnnStatus aclnnQuatToRotmatBwdGetWorkspaceSize(
    const aclTensor *quat,
    const aclTensor *vRotmat,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
```

```Cpp
aclnnStatus aclnnQuatToRotmatBwd(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnQuatToRotmatBwdGetWorkspaceSize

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
      <td>前向计算时的原始四元数，对应计算公式中的 $q=(w,x,y,z)$，通道 `c=0..3` 依次为 $w,x,y,z$。</td>
      <td>不支持空tensor。通道顺序为 $(w,x,y,z)$（实部在前）；与 `vRotmat` 的 B、N 必须一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 4, N)，第二维必须为4，B≥1，N≥1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>vRotmat</td>
      <td>输入</td>
      <td>旋转矩阵的上游梯度（形参名 `vRotmat`，语义对应 v_rotmat），`vRotmat[b,i,j,n]` 对应 $G_{ij}$，shape与正向输出相同。</td>
      <td>不支持空tensor。第二、三维必须为3，B、N与 `quat` 一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 3, 3, N)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>四元数的梯度（形参名 `out`，语义对应 v_quat），对应计算公式中的 $v\_quat$，shape与正向输入quat相同。</td>
      <td>不支持空tensor。第二维必须为4，B、N与 `quat` 一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 4, N)</td>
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
                <td>quat、vRotmat、out、workspaceSize或executor为空指针。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>quat、vRotmat或out的数据类型不是FLOAT，或数据格式不是ND。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>quat的维度不是3，或第二维不为4；vRotmat的维度不是4，或第二维、第三维不为3；quat与vRotmat的B或N不一致；B或N为0（空tensor）；B·N大于2^31-1。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>out的维度不是3，或第二维不为4，或B、N与quat不一致（输出描述符shape与由输入推导的shape不匹配）。</td>
            </tr>
        </tbody>
    </table>

## aclnnQuatToRotmatBwd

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnQuatToRotmatBwdGetWorkspaceSize获取。</td>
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
- 数据类型：`quat`、`vRotmat`、`out` 均为 FLOAT（仅支持 FP32，不支持 FLOAT16、BFLOAT16）；数据格式均为 ND。
- 内存布局：所有参数必须为连续Tensor，不支持非连续Tensor；不支持空tensor。
- 参数Shape：`quat` 与 `out` 为 (B, 4, N)（第二维固定为4）；`vRotmat` 为 (B, 3, 3, N)（第二、三维固定为3）；B≥1、N≥1，且同一接口内各参数的 B、N 必须一致；B·N 不超过 2^31-1。
- 通道与布局约定：`quat` 与 `out` 的分量顺序为 $(w, x, y, z)$（实部在前）；`vRotmat[b,i,j,n]` 为第 $i$ 行第 $j$ 列的上游梯度，布局与前向输出 `rotmat` 相同。
- 退化输入：当 $norm\_sq=w^2+x^2+y^2+z^2<10^{-7}$ 时，输出 `out` 逐位为 `+0.0`（退化分支优先于 IEEE 传播）。
- 特殊值：非退化样本中输入含 NaN 或 Inf 时不做特殊处理，结果按 IEEE 浮点运算规则传播。
- 确定性与Batch一致性：默认确定性实现；各 `(b,n)` 样本独立计算，默认Batch一致性实现。

**维度变量说明：**

- B：批次大小，表示一次处理的数据批次数量。
- N：每批次中的高斯球数量。

## 调用示例

以下为两段式调用反向接口的简洁完整示例；完整可运行示例（含 CPU float64 golden 比对与退化/尾块用例）见 `operators/quat_to_rotmat/examples/test_aclnn_quat_to_rotmat.cpp`。

```cpp
#include "acl/acl.h"
#include "aclnn_quat_to_rotmat_bwd.h"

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
    const int64_t vRotShape[] = {B, 3, 3, N};
    const size_t quatBytes = static_cast<size_t>(B * 4 * N) * sizeof(float);
    const size_t vRotBytes = static_cast<size_t>(B * 3 * 3 * N) * sizeof(float);

    CheckAcl(aclInit(nullptr), "aclInit");
    CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

    std::vector<float> quatHost(static_cast<size_t>(B * 4 * N), 0.5f);
    std::vector<float> vRotHost(static_cast<size_t>(B * 3 * 3 * N), 1.0f);
    void* quatDev = nullptr;
    void* vRotDev = nullptr;
    void* outDev = nullptr;
    CheckAcl(aclrtMalloc(&quatDev, quatBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc quat");
    CheckAcl(aclrtMalloc(&vRotDev, vRotBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc vRotmat");
    CheckAcl(aclrtMalloc(&outDev, quatBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc out");
    CheckAcl(aclrtMemcpy(quatDev, quatBytes, quatHost.data(), quatBytes, ACL_MEMCPY_HOST_TO_DEVICE),
             "aclrtMemcpy H2D quat");
    CheckAcl(aclrtMemcpy(vRotDev, vRotBytes, vRotHost.data(), vRotBytes, ACL_MEMCPY_HOST_TO_DEVICE),
             "aclrtMemcpy H2D vRotmat");

    const int64_t quatStrides[] = {4 * N, N, 1};
    const int64_t vRotStrides[] = {3 * 3 * N, 3 * N, N, 1};
    aclTensor* quat = aclCreateTensor(quatShape, 3, ACL_FLOAT, quatStrides, 0,
                                      ACL_FORMAT_ND, quatShape, 3, quatDev);
    aclTensor* vRotmat = aclCreateTensor(vRotShape, 4, ACL_FLOAT, vRotStrides, 0,
                                         ACL_FORMAT_ND, vRotShape, 4, vRotDev);
    aclTensor* out = aclCreateTensor(quatShape, 3, ACL_FLOAT, quatStrides, 0,
                                     ACL_FORMAT_ND, quatShape, 3, outDev);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CheckAclnn(aclnnQuatToRotmatBwdGetWorkspaceSize(quat, vRotmat, out, &workspaceSize, &executor),
               "aclnnQuatToRotmatBwdGetWorkspaceSize");
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CheckAcl(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
    }
    CheckAclnn(aclnnQuatToRotmatBwd(workspace, workspaceSize, executor, stream), "aclnnQuatToRotmatBwd");
    CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    std::vector<float> outHost(static_cast<size_t>(B * 4 * N), 0.0f);
    CheckAcl(aclrtMemcpy(outHost.data(), quatBytes, outDev, quatBytes, ACL_MEMCPY_DEVICE_TO_HOST),
             "aclrtMemcpy D2H out");
    std::printf("bwd out[0..3] = %.6f %.6f %.6f %.6f\n", outHost[0], outHost[1], outHost[2], outHost[3]);

    aclDestroyAclOpExecutor(executor);
    aclDestroyTensor(quat);
    aclDestroyTensor(vRotmat);
    aclDestroyTensor(out);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(quatDev);
    aclrtFree(vRotDev);
    aclrtFree(outDev);
    CheckAcl(aclrtDestroyStream(stream), "aclrtDestroyStream");
    CheckAcl(aclrtResetDevice(0), "aclrtResetDevice");
    CheckAcl(aclFinalize(), "aclFinalize");
    return 0;
}
```
