# aclnnQuatToRotmatFwd

[View Source Code (arch35)](https://gitcode.com/cann/gauss-splat/blob/master/kernels/quat_to_rotmat_fwd/op_kernel/arch35/quat_to_rotmat_fwd.cpp)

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

- Interface function: `quat_to_rotmat_fwd` applies a safe normalization to each quaternion in 3D Gaussian Splatting and converts it into a 3x3 rotation matrix. The input `quat` uses the channel-first layout with shape `(B, 4, N)`, and the output `rotmat` (parameter name `out`) has shape `(B, 3, 3, N)`. For the paired backward interface, see [aclnnQuatToRotmatBwd](aclnnQuatToRotmatBwd_en.md).
- Channel and layout convention:
  - For `quat[b,c,n]`, channels `c=0,1,2,3` are the quaternion components $w,x,y,z$ (wxyz order), corresponding to $q=(w,x,y,z)$ in the formulas.
  - `out[b,i,j,n]` (`i,j=0,1,2`) is the element $R_{ij}$ at row $i$, column $j$ of the rotation matrix, satisfying the convention that $R\cdot v$ acts on the column vector $v$.
- Computation formula:
  - Step 1: Safe normalization. Let $norm\_sq = w^2+x^2+y^2+z^2$ and $\varepsilon = 10^{-7}$ (an FP32 constant, strict less-than comparison):

    $$
    (\hat w,\hat x,\hat y,\hat z)=
    \begin{cases}
    (1,0,0,0), & norm\_sq < \varepsilon\\[4pt]
    (w,x,y,z)\cdot inv\_s,\ \ inv\_s=1/\sqrt{norm\_sq}, & \text{otherwise}
    \end{cases}
    $$

  - Step 2: Build the rotation matrix from the normalized quaternion:

    $$
    \begin{aligned}
    R_{00} &= 1-2(\hat y^2+\hat z^2), & R_{01} &= 2(\hat x\hat y-\hat w\hat z), & R_{02} &= 2(\hat x\hat z+\hat w\hat y)\\
    R_{10} &= 2(\hat x\hat y+\hat w\hat z), & R_{11} &= 1-2(\hat x^2+\hat z^2), & R_{12} &= 2(\hat y\hat z-\hat w\hat x)\\
    R_{20} &= 2(\hat x\hat z-\hat w\hat y), & R_{21} &= 2(\hat y\hat z+\hat w\hat x), & R_{22} &= 1-2(\hat x^2+\hat y^2)
    \end{aligned}
    $$

- Degenerate semantics: When $norm\_sq < 10^{-7}$, the normalized quaternion is taken as $(1,0,0,0)$, and the output is exactly the identity matrix (diagonal `1.0`, off-diagonal `+0.0`).
- Computation example: For `B=1,N=1` and `quat=[0.5,0.5,0.5,0.5]` (wxyz, unit length), the 9 plane elements of `out` in the order `R00,R01,R02,R10,R11,R12,R20,R21,R22` are `[0,0,1, 1,0,0, 0,1,0]`; if `quat=[0,0,0,0]`, the 9 elements are `[1,0,0, 0,1,0, 0,0,1]`.

## Function Prototype

Each operator is divided into a two-stage interface. You must first call the "aclnnQuatToRotmatFwdGetWorkspaceSize" interface to obtain the required workspace size and the executor that contains the operator computation process, and then call the "aclnnQuatToRotmatFwd" interface to execute the computation.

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
      <td>Raw quaternion, corresponding to $q=(w,x,y,z)$ in the formulas; channels `c=0..3` are $w,x,y,z$ in order.</td>
      <td>Empty tensors are not supported. Component order is $(w,x,y,z)$ (real part first); the kernel performs safe normalization internally, so the caller does not need to pre-normalize it.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 4, N), second dimension must be 4, B≥1, N≥1</td>
      <td>No</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Rotation matrix output (parameter name `out`, semantically rotmat); `out[b,i,j,n]` corresponds to $R_{ij}$.</td>
      <td>Empty tensors are not supported. The second and third dimensions must be 3, and B and N must match `quat`.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(B, 3, 3, N)</td>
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
                <td>quat, out, workspaceSize, or executor is a null pointer.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>The data type of quat or out is not FLOAT, or the data format is not ND.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>The rank of quat is not 3, or its second dimension is not 4; B or N is 0 (empty tensor); B·N is greater than 2^31-1.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>The rank of out is not 4, or its second or third dimension is not 3, or B or N does not match quat (the output descriptor shape does not match the shape inferred from the input).</td>
            </tr>
        </tbody>
    </table>

## aclnnQuatToRotmatFwd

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
      <td>Workspace size allocated on the device side, obtained by the first-stage interface aclnnQuatToRotmatFwdGetWorkspaceSize.</td>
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
- Data types: `quat` and `out` are FLOAT (FP32 only; FLOAT16 and BFLOAT16 are not supported); the data format is ND for both.
- Memory layout: All parameters must be contiguous tensors; non-contiguous tensors are not supported, and empty tensors are not supported.
- Parameter shapes: `quat` is (B, 4, N) (the second dimension is fixed to 4); `out` is (B, 3, 3, N) (the second and third dimensions are fixed to 3); B≥1, N≥1, and B and N must match between `quat` and `out`; B·N must not exceed 2^31-1.
- Channel and layout convention: The component order of `quat` is $(w, x, y, z)$ (real part first); `out[b,i,j,n]` is the element at row $i$, column $j$ of the rotation matrix, satisfying the convention that $R\cdot v$ acts on the column vector $v$.
- Degenerate input: When $norm\_sq=w^2+x^2+y^2+z^2<10^{-7}$, the output is bitwise the identity matrix (diagonal `1.0`, off-diagonal `+0.0`).
- Special values: NaN or Inf in the input is not specially handled, and results propagate according to IEEE floating-point rules.
- Determinism and batch consistency: Deterministic implementation by default; each `(b,n)` sample is computed independently, with batch consistency by default.

**Dimension Variable Description:**

- B: Batch size, indicating the number of data batches processed at a time.
- N: Number of Gaussian spheres in each batch.

## Calling Example

The following is a concise, complete two-stage example for calling the forward interface; for a full runnable example (including CPU float64 golden comparison and degenerate/tail cases), see `operators/quat_to_rotmat/examples/test_aclnn_quat_to_rotmat.cpp`.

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
    // quat=(0.5,0.5,0.5,0.5) is a unit quaternion, R00=0, R01=0, R02=1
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
