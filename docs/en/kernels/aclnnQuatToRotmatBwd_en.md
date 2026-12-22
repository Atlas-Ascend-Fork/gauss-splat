# aclnnQuatToRotmatBwd

[View Source Code (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/quat_to_rotmat_bwd/op_kernel/arch35/quat_to_rotmat_bwd.cpp)

## Product Support

| Product                                                     | Supported |
| :------------------------------------------------------- | :------: |
| Ascend 950PR/Ascend 950DT                   |    Yes    |
| Atlas A3 training series products/Atlas A3 inference series products |    No    |
| Atlas A2 training series products/Atlas A2 inference series products |    No    |
| Atlas 200I/500 A2 inference products                  |    No    |
| Atlas inference series products                          |    No    |
| Atlas training series products                          |    No    |

## Function Description

- Interface function: `quat_to_rotmat_bwd` is the backward interface of [aclnnQuatToRotmatFwd](aclnnQuatToRotmatFwd_en.md). Given the forward input `quat` and the upstream gradient `v_rotmat` (corresponding to the forward output `rotmat`), it computes `v_quat` (corresponding to `quat`) by chaining gradients through the safe normalization. The input `quat` uses the channel-first layout with shape `(B, 4, N)`; `v_rotmat` has shape `(B, 3, 3, N)`; the output `v_quat` (parameter name `out`) has shape `(B, 4, N)`.
- Channel and layout convention:
  - For `quat[b,c,n]`, channels `c=0,1,2,3` are the quaternion components $w,x,y,z$ (wxyz order), corresponding to $q=(w,x,y,z)$ in the formulas.
  - `v_rotmat[b,i,j,n]` (`i,j=0,1,2`) is the upstream gradient $\partial L/\partial R_{ij}$, corresponding to $G_{ij}$ in the formulas.
  - `out[b,c,n]` is the quaternion gradient $\partial L/\partial q_c$, corresponding to $v\_quat$ in the formulas, with channels in wxyz order.
- Computation formula: Let $norm\_sq = w^2+x^2+y^2+z^2$ and $\varepsilon = 10^{-7}$ (an FP32 constant, strict less-than comparison):

  - If $norm\_sq < \varepsilon$, then $v\_quat=(0,0,0,0)$ (bitwise `+0.0`; the degenerate branch takes precedence over NaN/Inf propagation).
  - Otherwise, first compute the gradient with respect to the normalized quaternion $g=(g_w,g_x,g_y,g_z)$, where $\hat q = q\cdot inv\_s$ and $inv\_s = 1/\sqrt{norm\_sq}$:

    $$
    \begin{aligned}
    g_w &= 2\,[\hat x(G_{21}-G_{12})+\hat y(G_{02}-G_{20})+\hat z(G_{10}-G_{01})]\\
    g_x &= 2\,[\hat y(G_{01}+G_{10})+\hat z(G_{02}+G_{20})-2\hat x(G_{11}+G_{22})+\hat w(G_{21}-G_{12})]\\
    g_y &= 2\,[\hat x(G_{01}+G_{10})+\hat z(G_{12}+G_{21})-2\hat y(G_{00}+G_{22})+\hat w(G_{02}-G_{20})]\\
    g_z &= 2\,[\hat x(G_{02}+G_{20})+\hat y(G_{12}+G_{21})-2\hat z(G_{00}+G_{11})+\hat w(G_{10}-G_{01})]
    \end{aligned}
    $$

  - Then chain through the normalization ($q\cdot g = w\,g_w+x\,g_x+y\,g_y+z\,g_z$, $inv\_s=1/\sqrt{norm\_sq}$):

    $$
    v\_quat_k = g_k\cdot inv\_s - q_k\cdot(q\cdot g)\cdot inv\_s^3,\qquad k\in\{w,x,y,z\}
    $$

- Degenerate semantics: When $norm\_sq < 10^{-7}$, all four channels of the output `v_quat` are bitwise `+0.0`, regardless of `v_rotmat`.

## Function Prototype

Each operator is divided into a two-stage interface. You must first call the "aclnnQuatToRotmatBwdGetWorkspaceSize" interface to obtain the required workspace size and the executor that contains the operator computation process, and then call the "aclnnQuatToRotmatBwd" interface to execute the computation.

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

- **Parameter Description:**
  
  <table style="width: 100%">
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Usage Notes</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>quat</td>
      <td>Input</td>
      <td>Raw quaternion used in the forward computation, corresponding to $q=(w,x,y,z)$ in the formulas; channels `c=0..3` are $w,x,y,z$ in order.</td>
      <td>Empty tensors are not supported. Component order is $(w,x,y,z)$ (real part first); B and N must match `vRotmat`.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 4, N), second dimension must be 4, B≥1, N≥1</td>
      <td>No</td>
    </tr>
    <tr>
      <td>vRotmat</td>
      <td>Input</td>
      <td>Upstream gradient of the rotation matrix (parameter name `vRotmat`, semantically v_rotmat); `vRotmat[b,i,j,n]` corresponds to $G_{ij}$, and its shape matches the forward output.</td>
      <td>Empty tensors are not supported. The second and third dimensions must be 3, and B and N must match `quat`.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 3, 3, N)</td>
      <td>No</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Gradient of the quaternion (parameter name `out`, semantically v_quat), corresponding to $v\_quat$ in the formulas; its shape matches the forward input quat.</td>
      <td>Empty tensors are not supported. The second dimension must be 4, and B and N must match `quat`.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 4, N)</td>
      <td>No</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size that needs to be allocated on the device side.</td>
      <td>This interface has no user workspace; the returned value contains only the system workspace.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>
- **Return Value:**
  
  aclnnStatus: Returns a status code. For details, refer to [aclnn Return Codes](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/aclnn_return_code.md).
  
  The first-stage interface completes input parameter validation and reports errors in the following scenarios:
  
  <table style="width: 100%">
        <thead>
            <th>Return Value</th>
            <th>Error Code</th>
            <th>Description</th>
        </thead>
        <tbody>
            <tr>
                <td>ACLNN_SUCCESS</td>
                <td>0</td>
                <td>Parameter validation passes and the interface returns success.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_NULLPTR</td>
                <td>161001</td>
                <td>quat, vRotmat, out, workspaceSize, or executor is a null pointer.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>The data type of quat, vRotmat, or out is not FLOAT, or the data format is not ND.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>The rank of quat is not 3, or its second dimension is not 4; the rank of vRotmat is not 4, or its second or third dimension is not 3; B or N of quat and vRotmat does not match; B or N is 0 (empty tensor); B·N is greater than 2^31-1.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>The rank of out is not 3, or its second dimension is not 4, or B or N does not match quat (the output descriptor shape does not match the shape inferred from the input).</td>
            </tr>
        </tbody>
    </table>

## aclnnQuatToRotmatBwd

- **Parameter Description:**
  
  <table style="width: 100%">
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the device side, obtained by the first-stage interface aclnnQuatToRotmatBwdGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>
- **Return Value:**
  
  aclnnStatus: Returns a status code. For details, refer to [aclnn Return Codes](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/aclnn_return_code.md).

## Constraints

- Product support: Only Ascend 950PR/Ascend 950DT (arch35) is supported; other products are not supported.
- Data types: `quat`, `vRotmat`, and `out` are FLOAT (FP32 only; FLOAT16 and BFLOAT16 are not supported); the data format is ND for all.
- Memory layout: All parameters must be contiguous tensors; non-contiguous tensors are not supported, and empty tensors are not supported.
- Parameter shapes: `quat` and `out` are (B, 4, N) (the second dimension is fixed to 4); `vRotmat` is (B, 3, 3, N) (the second and third dimensions are fixed to 3); B≥1, N≥1, and B and N must match across all parameters of the same interface; B·N must not exceed 2^31-1.
- Channel and layout convention: The component order of `quat` and `out` is $(w, x, y, z)$ (real part first); `vRotmat[b,i,j,n]` is the upstream gradient at row $i$, column $j$, with the same layout as the forward output `rotmat`.
- Degenerate input: When $norm\_sq=w^2+x^2+y^2+z^2<10^{-7}$, the output `out` is bitwise `+0.0` (the degenerate branch takes precedence over IEEE propagation).
- Special values: For non-degenerate samples, NaN or Inf in the input is not specially handled, and results propagate according to IEEE floating-point rules.
- Determinism and batch consistency: Deterministic implementation by default; each `(b,n)` sample is computed independently, with batch consistency by default.

**Dimension Variable Description:**

- B: Batch size, indicating the number of data batches processed at a time.
- N: Number of Gaussian spheres in each batch.

## Calling Example

The following is a concise, complete two-stage example for calling the backward interface; for a full runnable example (including CPU float64 golden comparison and degenerate/tail cases), see `operators/quat_to_rotmat/examples/test_aclnn_quat_to_rotmat.cpp`.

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
