# 3dgs 与 CBS 同功能算子实现差异分析及同步记录

## 1. 背景与范围

`gauss-splat_fork_cbs2.0` 同时承载 3dgs 基线与 CBS（cube-based splatting）两条训练路径。前期已完成接口归一（删除 `*_cbs` 冗余 Python 封装 / C++ 包装 / aclnn 算子），本文针对两条路径**共用**的 7 个算子，对比 fork 内 3dgs 实现（`kernels/<op>/op_kernel/arch35`）与 CBS 原仓实现（`cann-recipes-spatial-intelligence/meta_gauss_render/npu/kernels/<op>/op_kernel/arch35`），确定各自最优实现并同步到 fork。

对比方法：去除 license 头、空白归一化后 diff；对自动生成的 SIMT 代码进一步归一化临时寄存器编号与 Load/Store API 风格后 diff；对数学公式逐项核对。

## 2. 总览

| 算子 | fork 3dgs (arch35) | CBS 原仓 (arch35) | 结论 | 动作 |
|---|---|---|---|---|
| `gaussian_filter` | kernel 体与 CBS **逐字节一致**；aclnn proto 用 `supportFeatures` 位掩码 | 同一 kernel；proto 为 B/C/N/if_depth_correct 等 11 个 attr | 等价 | 无需同步（接口已归一） |
| `projection_three_dims_gaussian_forward` | 1996 行 | 归一化后 **0 行差异**；host 仅 attr 读取类型/语句顺序不同 | 等价 | 无需同步 |
| `fully_fused_projection_bwd` | 再生成超集：`DataCopy/DATA_BLOCK_COPY` 风格、`support_features` 门控、相机梯度按需计算、`_zero_camera_grad_tail` 守护 | 旧代码生成风格（`LoadAlign/StoreAlign`）、全部功能常开 | **fork 更优** | 无需同步 |
| `spherical_harmonics_forward` | 903 行：`TQue` 深度 2 的 ping-pong 子 tile 流水 + degree0 快路径（`_degree0_vf.h`），host 含 degree0 专用 tiling | 530 行：串行 `CopyIn → ComputingOutput → CopyOut` | **fork 更优** | 无需同步 |
| `spherical_harmonics_bwd` | 1258 行：`TQue<VECIN,2>` 排队流水 + degree0 特化（`CopyInVColorsDegree0`/`ZeroVDirsDegree0`） | 969 行：串行 | **fork 更优** | 无需同步 |
| `sh_preprocess`（前向） | 117 行：单缓冲串行，UB 向量 API | 290 行：**输入/输出各 2 slot 的 ping-pong 双缓冲** + MicroAPI 寄存器计算 | **CBS 更优** | **已同步到 fork** |
| `sh_preprocess_bwd` | 252 行：`v_means` 全程寄存器驻留，串行 | 349 行：norm² 溢出 UB，串行；相机梯度在 kernel 内 AtomicAdd | fork 计算路径更优；CBS 仅多一个 kernel 内相机梯度累加的微优化 | 保持 fork（见 §6） |

## 3. 逐算子分析

### 3.1 gaussian_filter

- 两边 `gaussian_filter_vec.h` / `gaussian_filter_cube.h` / 全部 `_phase*_vf.h` / `tensorutils.h` 归一化后差异为 0，入口 `gaussian_filter.cpp` 仅参数名与 tiling 字段名不同。
- 差异只在 aclnn proto：CBS 原仓把 B/C/N/width/height/if_depth_correct/color_dims/sigma_len/M 全部作为 attr 传入并由 host 推断输出形状；fork 3dgs 版从输入形状推导维度，用 `supportFeatures` bit0 表达深度修正。kernel 对两者的处理完全相同。
- 结论：fork 现有实现即为最优，前一轮已删除 CBS 风格的 `gaussian_filter_cbs` 副本。

### 3.2 projection_three_dims_gaussian_forward

- kernel（arch35）归一化后 0 行差异。
- host：fork 以 `int32_t` 读取宽高/camera_model，CBS 以 `uint32_t` 读取；可选输入检查顺序不同。无功能差异。

### 3.3 fully_fused_projection_bwd

| 维度 | fork 3dgs | CBS 原仓 |
|---|---|---|
| 代码生成 | `MicroAPI::DataCopy<DATA_BLOCK_COPY>`，标量寄存器复用 | `LoadAlign/StoreAlign`，寄存器数组 |
| `v_means`/相机协方差梯度 | 完全一致：`camera_grad += Jᵀ·(2·Vc·(J·R)·Cw)`，仅展开顺序不同 | 同 |
| `dL/dsigma` | `vvi·depth·inv_s²·(vi_in/dc)` | 相同公式，括号结合顺序不同 |
| 功能门控 | `support_features` bit0 深度修正 / bit3 alpha_max+grad_abs 通道 / bit4 相机梯度（`need_camera_grad` 跳过 `_build_camera_mean_intrinsic_grad` 等调用） | 全部常开 |
| 展开因子 | 每 task 23 次 helper 调用 | 14 次 |
| `filter`/`vR` | 仅用于 host 形状推导 / 预留输出，kernel 不消费 | 无 |

结论：fork 为同一算法的再生成超集版本，保留 fork 实现。

### 3.4 / 3.5 spherical_harmonics_forward / spherical_harmonics_bwd

- fork 前向将每个 tile 切成 `DEGREE0_PIPELINE_DUB_DEPTH = 2` 个 ping-pong 子 tile（`CoeffsQue`/`OutputQue`/`OutputQue14` 深度 2），并对 `degree == 1` 提供 `ProcessDegree0` 快路径；host 对 degree0 使用专用 tiling（`minTaskPerCore = 1170`）。
- fork 反向使用 `TQue<VECIN, 2>` / `TQue<VECOUT, 2>` 排队流水（`CopyInDirsQueued` / `DrainVDirsQueued` / `PipelineUbGap`），并针对 degree0 零化 `vDirs`。
- CBS 原仓两者均为串行单缓冲实现，无 fork 缺失的优化。保留 fork。

### 3.6 sh_preprocess（前向）—— 已同步 CBS ping-pong 实现

**fork 原实现（串行）**：每轮 `wait(V→MTE2) → CopyIn → wait(MTE2→V) → UB 向量计算(Adds/Mul/Add/Sqrt/Div) → wait(V→MTE3) → CopyOut → wait(MTE3→V)`，下一轮的搬入必须等上一轮搬出**完成**，MTE2 与 MTE3 无重叠；单缓冲占 7 个浮点数组/元素。

**CBS 实现（ping-pong）**：

- UB 布局：`meansBuf_` 2 个输入 slot、`dirsBuf_` 2 个输出 slot、`normBuf_` 共享 1 个；每个 slot 按奇偶使用 `EVENT_ID0/1`，通道按 64 float（一个向量寄存器）对齐。
- 事件协议（每个 slot 独立计数，无跨 slot FIFO 混用）：
  - `(V→MTE2, e)`：输入 slot 可写 ← 初始化置位 / 第 i−2 轮"计算读完输入"置位
  - `(MTE2→V, e)`：输入已搬入 ← 本轮置位后立即等待
  - `(V→MTE3, e)`：输出就绪 ← 本轮置位后立即等待
  - `(MTE3→V, e)`：输出 slot 可写 ← 初始化置位 / 第 i−2 轮搬出完成置位
- 效果：第 i+1 轮的 CopyIn 不再等待第 i 轮 CopyOut 完成，**MTE2 与 MTE3 重叠**；计算阶段仍等待本轮搬入（非 V/MTE2 两级软件流水）。
- 计算路径：`dirs = means − o` 与 `norm² = dx²+dy²+dz²` 在 MicroAPI 寄存器内完成并把 dirs / norm² 写回 UB，`Sqrt` 与 3 次 `Div` 在 UB 执行；与 fork 原版的运算顺序相同（Adds→Mul→Add→Add→Sqrt→Div），数值结果应与串行版一致。

**同步时的适配**（`kernels/sh_preprocess/op_kernel/arch35/sh_preprocess.cpp`）：

1. 删除 CBS 中 `batchSize` 的 `totalIters = batchSize × taskLoop_` 乘法——该循环不改变 GM 偏移，batch>1 时只是重复计算同一结果；因此 fork 的 tiling 结构无需新增 `batchSize` 字段。
2. 删除未被 `Process()` 调用的 `CopyInChannelsEx` / `CopyOutChannelsEx`（为 `sh_coeffs` 预留的死代码）。
3. 修复空闲核问题：CBS 版 `Init` 在 `taskStartIdx_ >= gaussianNum_` 时提前返回而未初始化 `taskLoop_`，`Process` 会读到未定义值；同步版在 `Init` 开头置 `taskLoop_ = 0`，`Process` 据此直接返回。
4. 保留 fork 的 license 头与 `#include "kernel_utils.h"`（fork 其它 arch35 kernel 已使用该头）。

**host tiling 同步**（`kernels/sh_preprocess/op_host/arch35/sh_preprocess.cpp`）：UB 预算由 7 floats/loop 改为 `(3×2×2 + 1) = 13` floats/loop，`taskNumPerLoop` 相应缩小。通道 64 对齐带来的额外占用（≤ 63×13×4 ≈ 3.2 KB）落在 20% 的 UB 余量内，与 CBS 原仓一致。

### 3.7 sh_preprocess_bwd

| 维度 | fork 3dgs | CBS 原仓 |
|---|---|---|
| `v_means = (v − (r·v)r)/‖d‖` | `dot`/`norm` 全程寄存器，`Sqrt`/`Div` 亦在寄存器 | `norm²` 写回 UB，`Sqrt`/3×`Div` 在 UB |
| 流水 | 串行单缓冲 | 串行单缓冲（**无 ping-pong**） |
| 相机梯度 | host 侧 `v_camtoworlds[0,:3,3] = −v_means.sum(dim=1)` | kernel 内 `ReduceSum` + 跨核 `AtomicAdd` |

两边均无 ping-pong。fork 的 `v_means` 计算路径更优；CBS 唯一多出的是 kernel 内相机梯度累加（省去 host 侧 `zeros_like`/`sum`/赋值三次小算子下发）。因该优化需改动 aclnn proto（新增输出）并放弃 3dgs 的接口，本次不合并，列为后续可选项。

## 4. 本次同步改动

| 文件 | 改动 |
|---|---|
| `kernels/sh_preprocess/op_kernel/arch35/sh_preprocess.cpp` | 替换为 CBS ping-pong 双缓冲 kernel（去除 batchSize 乘法与 Ex 死代码，修复空闲核 `taskLoop_` 未初始化） |
| `kernels/sh_preprocess/op_host/arch35/sh_preprocess.cpp` | UB 预算 `bufPerLoop` 由 7 改为 13 floats/loop |

aclnn proto、tiling 结构体、Python 接口均未变化。

## 5. 上板验证清单

1. 重新编译 op 包（arch35）并确认 `sh_preprocess` 的 `taskNumPerLoop` 随新 UB 预算正确缩小（日志/tiling 打印）。
2. 数值：`sh_preprocess(camtoworlds, means)` 与同步前（串行版）输出逐元素比对，期望容差内一致（运算顺序相同）。
3. 反向：`sh_preprocess` 前后向联调，`v_means`、`v_camtoworlds` 与基线一致。
4. 性能：对 N = 10⁵ / 10⁶ / 5×10⁶ 分别用 msprof 采集 `sh_preprocess` 耗时，确认 MTE2/MTE3 重叠带来收益；大 N 时关注 UB 占用（13×Align64(taskNumPerLoop)×4 ≤ 0.8×UB）。
5. 边界：N 小于单个 tile（taskLoop = 1，仅 slot0 使用）、N 不能被 64 整除（尾块 pad）、核数大于 N（空闲核直接返回）。

## 6. 后续优化建议

- `sh_preprocess_bwd` 可按 §3.6 相同协议改造为 ping-pong（输入 means/rays_d/v_rays_d 三组各 2 slot，输出 v_means 2 slot），当前两边均为串行。
- `sh_preprocess` 前向可进一步做 V/MTE2 两级软件流水（先发起第 i+1 轮 CopyIn，再计算第 i 轮），使计算与搬入也重叠。
- 若需省去 host 侧相机梯度三次小算子下发，可为 `aclnnShPreprocessBwd` 增加可选输出 `v_camtoworlds`，把 CBS 的 kernel 内累加作为可选能力合入。
