# fastgs_style — FastGS 风格训练流水线

本目录是 `examples/train.py` 的 **FastGS 风格增强流水线**：以并行包的形式扩展上游原生训练
（tile 覆盖盒收缩、tile 采样、VCD 致密化门控、周期剪枝、稀疏后相位、训练分辨率调度）。
三件套中 `rasterization/config.py` 与 `gsplat/strategy/adc.py` 与上游逐字一致；
`rasterization/runner.py` 仅在渲染包装类 `ascend_rasterize_splats` 上新增 `config_extra`
透传参数（缺省全图渲染，上游原有调用点零改动）；不带开关运行时本包完全不加载。

> 命名为 `fastgs_style` 而非 `fastgs`：本包以 FastGS 论文技术为主体，同时包含部分
> 自研扩展（如分辨率调度），并非与 FastGS 论文一一对应。

## 目录结构与共享层改动

```text
fastgs_style/
├── __init__.py   包标识：train.py 按 cfg.__class__.__module__ 前缀路由到本包
├── config.py     FastGSConfig：继承 rasterization.Config，新增 fastgs_* / res_schedule 字段
├── dataset.py    MultiScaleDataset：继承 datasets.colmap.Dataset，多尺度加载（scale/缓存/K 缩放）
├── runner.py     FastGSRunner：继承 rasterization.Runner，覆写 train()（上游原版逻辑副本 + FastGS 块）
├── strategy.py   FastGSADCStrategy：继承 gsplat ADCStrategy，只覆写 _grow_gs / _prune_gs
└── README.md     本文件
```

共享层（为两条 pipeline 共用，默认参数 = 上游原生行为）：  

| 文件 | 改动 | 默认安全性 |
|---|---|---|
| `gauss_splat/ops/rendering.py` | `ConfigData.bbox_mult` 字段；`ConfigExtra(tile_sample_ratio)` 选装结构 | 不传即全图渲染 |
| `examples/rasterization/runner.py` | 渲染包装类 `ascend_rasterize_splats` 新增 `config_extra` 透传参数 | 缺省 `ConfigExtra()`（ratio=1.0）= 全图渲染，上游原有调用点零改动 |
| `gauss_splat/csrc` + `kernels/flash_gaussian_build_mask` | 算子新增 `bbox_mult` Float attr（w2 = 2·bbox_mult·ln(256·op)） | bbox_mult=1.0 逐位等价原行为 |
| `examples/datasets/colmap.py`、`rasterization/utils.py` | 无改动 | — |

装配链：`tyro.cli(FastGSConfig)` → `main()` 按 `cfg.__class__.__module__` 选中
`FastGSRunner` → 继承的上游原版 `__init__` 自动装入 FastGS 策略 → 覆写的 `train()` 生效。

## 快速开始

开关二选一：命令行 `--fastgs` 或环境变量 `FASTGS=1`（多卡推荐 env，见下文「开关机制」）。
在 `examples` 目录执行：

```bash
# 上游原生流水线（不带开关，行为与上游逐位一致）
python train.py --data_dir data/360_v2/garden --result_dir results/garden

# FastGS 流水线，全部使用推荐默认值
python train.py --fastgs --data_dir data/360_v2/garden --result_dir results/garden_fastgs
FASTGS=1 python train.py --data_dir data/360_v2/garden --result_dir results/garden_fastgs

# 覆盖任意参数（bool 字段用 --no-x 关闭；嵌套 strategy 用点号路径）
python train.py --fastgs \
    --data_dir data/360_v2/garden --result_dir results/garden_fastgs \
    --fastgs-bbox-mult 0.7 \
    --tile-sample-ratio 0.3 \
    --no-fastgs-vcd \
    --strategy.fastgs-prune-budget 0.3

# 分辨率调度组合（详见下文）
python train.py --fastgs --res-schedule thirds --data_dir ... --result_dir ...

# 查看全部字段（含继承自上游原版 Config 的字段）、默认值与注释
python train.py --fastgs --help
```

## 开关机制

- `_use_fastgs()` 只在父进程裁决一次：先查 `FASTGS`（大小写不敏感，`1`/`true` 为真），
  再查 argv 中的裸 `--fastgs`；两者同时存在时 env 优先。
- 裁决结果决定 `tyro.cli` 解析 `FastGSConfig` 还是上游原版 `Config`；`--fastgs` 本身会被
  从 argv 剥除后再解析（tyro 不认识它）。
- 多卡时 `cli()` 经 `torch.multiprocessing.spawn` 起子进程，子进程按
  `cfg.__class__.__module__`（随 cfg pickle 传递）路由 Runner，不依赖 argv/env——
  因此 `--fastgs` 在多卡也能正确工作；推荐 env 是因为启动脚本/调度器可能改写 argv，
  环境变量在包装链中最稳。

## 参数手册（FastGSConfig 新增字段）

默认值即推荐配置；所有字段均可用命令行覆盖（snake_case → kebab-case）。

### 致密化（VCD 相关）

| 字段 | CLI | 默认 | 含义 |
|---|---|---|---|
| `fastgs_vcd` | `--fastgs-vcd` / `--no-fastgs-vcd` | `True` | VCD（View-Coherent Densification）统计与门控总开关。关闭后生长门控退化为纯梯度判断、budgeted prune 退化为全量剪枝、VCP 一并失效 |
| `fastgs_err_thresh` | `--fastgs-err-thresh` | `0.04` | 像素误差归一化后判定"高误差"的阈值 |
| `fastgs_vcd_min_count` | `--fastgs-vcd-min-count` | `3` | 生长门控：仅当某高斯在 ≥N 个视角被判高误差才允许 clone/split |

### 渲染加速（内核 + 采样）

| 字段 | CLI | 默认 | 含义 |
|---|---|---|---|
| `fastgs_bbox_mult` | `--fastgs-bbox-mult` | `0.5` | 紧凑盒乘数：内核按 `w2 = 2·bbox_mult·ln(256·op)` 收缩高斯 tile 覆盖盒。取值 (0.0, 1.0]，1.0 = 原行为；误用只会优雅降质（不产生垃圾像素） |
| `tile_sample_ratio` | `--tile-sample-ratio` | `0.5` | tile 采样：每训练步只渲染 round(该比例×tile总数) 个 tile（**按数量抽取，任意比例精确生效**，如 0.75 = 75%），起始位置逐步轮转，覆盖全部 tile 需 ⌈1/ratio⌉ 步（0.75→2 步、0.3→4 步），且每 T 步内
每个 tile 恰好被渲染 ratio×T 次。跳过 tile 的像素未定义，runner 自动做 GT 填充 + 按实际比例去偏的 loss 补偿；eval 恒为全图 |

### 剪枝与后相位

| 字段 | CLI | 默认 | 含义 |
|---|---|---|---|
| `fastgs_vcp_opa` | `--fastgs-vcp-opa` | `0.1` | VCP：透明度低于此值标记为周期删除对象 |
| `fastgs_vcp_every` | `--fastgs-vcp-every` | `1000` | VCP 周期（步）；0 禁用 VCP |
| `fastgs_vcp_frac` | `--fastgs-vcp-frac` | `0.9` | VCP：周期内归一化平均误差（imp_n）超过此值也删除（持续高误差的幸存者） |
| `fastgs_post_start` | `--fastgs-post-start` | `0` | 后相位起点；0 = 自动（max_steps 的 50%）。开启后相位功能时 strategy 的 refine_stop_iter 被钳制到此步（生长到此为止） |
| `fastgs_sparse_opt` | `--fastgs-sparse-opt` / `--no-...` | `True` | 后相位优化器门控总开关 |
| `fastgs_sparse_opt_every1/2` | `--fastgs-sparse-opt-every1/2` | `32` / `64` | 后相位全量 optimizer step 间隔：(post_start, 4/3·post_start] 内 every1，之后 every2；VCP 步必然伴随全量 step |

### 策略子参数（嵌套 dataclass，点号路径）

| 字段 | CLI | 默认 | 含义 |
|---|---|---|---|
| `strategy.fastgs_prune_budget` | `--strategy.fastgs-prune-budget` | `0.5` | budgeted prune：每步只删除候选的该比例（按误差加权采样，高误差者优先删除）；0.0 = 关（全量删除候选） |

### 训练分辨率调度

| 字段 | CLI | 默认 | 含义 |
|---|---|---|---|
| `res_schedule` | `--res-schedule` | `full`（关） | 训练图像分辨率随步数调度；**eval 恒为全分辨率**。可选值：<br>· `full` 每步全分辨率（= 上游原生行为）<br>· `thirds` 前 1/3 步 1/4 分辨率，中 1/3 步 1/2，后 1/3 步全分辨率<br>· `quarter_then_full` 前 2/3 步 1/4，后 1/3 步全分辨率<br>· `half_then_full` 前 2/3 步 1/2，后 1/3 步全分辨率<br>· `half` / `quarter` 恒定半/四分之一分辨率（探针/基准测试用） |

分辨率调度由 `MultiScaleDataset`（`scale` 参数、`precompute_cache()` 预加载、K 矩阵同步
缩放、`patch_size/scale` 视场补偿）实现，`datasets/colmap.py` 零改动。切尺度时会清空
`camera_depth` 深度缓存并重置 VCD 累积器（各尺度窗口内统计自洽）。注意：调度开启时
各尺度图像全集预加载驻留内存（thirds 为 1/4+1/2+full 三份）。

## 机制速览

- **VCD**：每训练步在高斯中心处双线性采样归一化像素误差，跨视角累积出两个信号经
  `strategy_state` 交给策略——`vcd_ok`（≥N 视角高误差 → 门控 clone/split）、
  `vcd_imp_n`（归一化平均误差 → budgeted prune 采样权重）。信号仅统计"当步真正被
  渲染"的高斯（tile 采样跳过的不计入）。
- **bbox_mult**：纯内核侧行为，仅随 `ConfigData` 下发；loss 不需要任何补偿。
- **tile 采样**：随 `ConfigExtra` 显式下发；采样与 loss 补偿（GT 填充 + ÷ 实际比例）
  是绑定整体，只在 `FastGSRunner.train()` 内成对出现。直接裸调渲染 API 时需自行
  补偿，见下文「直接调用渲染 API」。
- **稀疏深度监督**：启用 `depth_loss` 时，仅对双线性插值所需的图内像素均已渲染的
  观测点计算平均视差误差。权重为零的邻点不影响判定。当前步没有可用观测时，
  深度损失为零。由于按有效观测数取平均，此项不再除以图块采样比例。
- **VCP**：后相位内每 `fastgs_vcp_every` 步删除"近透明 OR 周期内持续高误差"的高斯，
  然后重开一个 VCD 累积窗口。
- **后相位**：`fastgs_post_start` 起生长停止，优化器按 every1/every2 门控稀疏更新，
  VCP 周期剪枝，直至训练结束。

## 日志与输出说明

```text
[FastGS] post phase start=<step> (growth stops; sparse-opt/VCP active after)
[VCD] gaussian_ids unavailable, error stats skipped
[VCP] step <step> pruned <n> GS -><剩余点数>
[RES_CACHE] scale=1/<s> images=<n> precompute=<耗时>s
[RES_SCHEDULE] step=<step> scale=1/<s>
```

- `[FastGS]`：后相位起点确定时打印一次（rank 0）。
- `[VCD]`：arch22 内核不产出 `gaussian_ids` 时警告一次（误差统计跳过，仅 A5 全功能）。
- `[VCP]`：每次周期剪枝打印删除数与剩余点数。
- `[RES_CACHE]`：训练开始前每个非 1 尺度数据集的预加载耗时。
- `[RES_SCHEDULE]`：每次尺度切换打印（同时发生 VCD 累积器重置）。

进度条额外显示 `res=1/<scale>`；TensorBoard 记录 `train/res_scale`；
`stats json` 记录 `res_scale` 字段；其余 `[GS]` / `[DENSIFY]` / `[E2E]` 日志与
上游原生流水线含义一致（见 `examples/README.md`）。

## 与 baseline 的等价性保证

- 不带 `--fastgs`：fastgs_style 包不加载，命令行不出现任何 fastgs 字段。
- 带 `--fastgs` 但字段全默认：`bbox_mult=0.5`、`tile_sample_ratio=0.5`、VCD/VCP 开启
  是**推荐配置**（非上游原生行为）；想要"开了开关但仍逐位等价上游原生实现"，显式传
  `--fastgs-bbox-mult 1.0 --tile-sample-ratio 1.0 --no-fastgs-vcd --no-fastgs-sparse-opt
  --fastgs-vcp-every 0 --res-schedule full`。

## 直接调用渲染 API（高级）

`gauss_splat` 的 `rasterize()` 与渲染包装类的 `ascend_rasterize_splats()` 对外暴露。tile 采样是选装项：

```python
from gauss_splat import ConfigData, ConfigExtra

renders, depths, alphas, info = rasterizer.rasterize(
    gs, camera, config=ConfigData(..., bbox_mult=0.5),
    config_extra=ConfigExtra(tile_sample_ratio=0.5),
)
```

契约：采样后跳过 tile 的像素**未定义**，调用方必须读取 `info["tile_sample_mask"]` 与
`info["tile_sample_ratio_eff"]` 并自行做 GT 填充 + 去偏（参考 `runner.py` 的 loss 块）；
`bbox_mult` 只在 `ConfigData` 上，误用不产生垃圾像素，无需补偿。

## NPU 环境重编译提醒

本包涉及内核改动（`flash_gaussian_build_mask` 的 `bbox_mult` attr），同步代码到设备侧
后需重编译算子包与 gauss_splat 扩展（`bash build.sh` / `build.sh --a5`）后才能运行。
