# CBS 适配注意事项

> 适用范围：步骤一（算子归一）与步骤二（pipeline 适配）落地后的 `gauss-splat_fork_cbs2.0`。
> 配套：《步骤二开发文档记录.md》（方案与决策）、`CBS上板测试用例.md`（验证用例）。

---

## 1. 数值与梯度

| # | 注意点 | 位置 | 说明 |
|---|---|---|---|
| 1.1 | **渲染输入必须 clamp**：`inv_depths = 1.0 / depths.clamp(min=1e-6)` | `gauss_splat/ops/rendering_cbs.py` `_cbs_render` | 被剔除高斯的 `depths_culling` 为 0 或 `torch.empty` 残值；原仓 `1/depths` 会产生 inf，反向时 `v_depths = 0 × inf = NaN`。有效高斯深度 ≥ near_plane（0.01），clamp 不改变其数值 |
| 1.2 | **`alpha_max` / `grad_abs` 共用缓冲** | `rendering_cbs.py` → `rast_ctx.alpha_max/grad_abs` | 同一缓冲既作为 projection backward 的输出（`copy_` 写入），又作为 `cube_based_splatting` backward 的工作区（算子内先 `zero_()` 再写）。反向顺序为 cube backward → projection backward，最终内容为 projection backward 结果，与原仓一致；无需像原仓 runner 那样手动 `zero_()` |
| 1.3 | **weight loss 由两部分耦合**，不可单独删除其一 | `examples/rasterization/runner_cbs.py` `_extra_loss` + `cube_based_splatting(use_weight_loss=True)` | `_extra_loss` 定义损失并产生 `v_weight`；反向 kernel 仅在 `use_weight_loss != 0` 时执行 `d_weight += v_weight`（`stage2_compute_d_color_vf.h:115`）。两者通过 `cfg.use_weight_loss` 同时开关 |
| 1.4 | weight loss 在 9000~10000 步间 `weight_loss=0`，`k_scale_weight` 为 inf（已 detach） | `runner_cbs.py` `_extra_loss` | 与原仓一致；该区间 `loss` 实际不变（走 `else` 分支加 0），仅日志/中间量为 inf，不影响梯度 |

## 2. 球谐（SH）

| # | 注意点 | 位置 | 说明 |
|---|---|---|---|
| 2.1 | **Vi 单独一次 1 通道调用**，不拼接 4 通道 | `rendering_cbs.py` `_rasterization` | `vi_coeffs = view_features[:k, 0:1, :].unsqueeze(0)` → `[1,k,1,N]`，输出 `[1,1,N]`；阶数跟随当步 `sh_degree`（与 3dgs `rendering.py:333` 和原仓一致） |
| 2.2 | 系数通道数校验已放开为 `>= 1`，输出通道跟随 `coeffs` | `csrc/SphericalHarmonicsForward.cpp`、`SphericalHarmonicsBwd.cpp` | aclnn host 本就允许 `channelNum ∈ [1, 4]`（`MIN/MAX_CHANNEL_NUM`），bwd 还要求 `v_colors` 通道 == `coeffs` 通道。3dgs 始终传 3 通道，行为不变 |
| 2.3 | `features_sh`（Vi 系数）始终 N-first `[N, 25, 3]`，与 `is_channel_first` 无关 | `examples/rasterization/utils.py`、`runner_cbs.py` `_view_features` | channel-first 路径下 `rasterize()` 不做 N-first 转换，因此 `Rasterizer` 封装显式 `permute(1,2,0)`；N-first 路径由 `_gs_to_channel_first` 转换 |
| 2.4 | Vi 只用通道 0；通道 1、2 梯度恒 0 | 同 2.1 | 与原仓 `camera_sh[:, :k, 0:1]` 语义一致；`features_grad_hook` 对高阶项 /20 不变 |

## 3. 渲染阶段

| # | 注意点 | 位置 | 说明 |
|---|---|---|---|
| 3.1 | **仅支持单相机**（C == 1） | `rendering_cbs.py` `rasterize` | `vi` 为 per-Gaussian 量，原仓直传 projection 也只支持 C=1；C>1 直接 `ValueError` |
| 3.2 | `tile_size` 固定 16、初始透明度固定 1.0 | `runner_cbs.py` `_tile_size/_init_opacity`、`config.py` `TILE_SIZE_CBS/INIT_OPA_CBS` | CLI 的 `--tile_size`、`--init_opa` 对 cbs 后端无效 |
| 3.3 | `cube_based_splatting` 开关取原仓值 | `rendering_cbs.py` `_cbs_render` | `use_polynomial=False, use_tighter_culling=True, use_tightest_culling=False, use_approximate_bwd=True`；`use_tightest_culling` 会改变前向结果，数值对齐必须用原仓值 |
| 3.4 | `d_gs` 工作区通道数 = `6 + color_dim + 1` | `rast_ctx.py` `cbs_outputs_for(..., color_dim)` | RGB 时为 10；`color_dim` 进入复用键 |
| 3.5 | cbs 工作区（gather / `lb_sched` / `d_gs`）按 `(B,C,N,num_tile,block_dim,color_dim)` 复用 | `rast_ctx.py` `cbs_outputs_for` | N 变化（densify）或分辨率变化时自动重分配；`lb_sched` 为静态均匀调度（每 tile 一个 bin），`lb_sched_bwd` 用 `block_dim // 2` |
| 3.6 | 返回契约与 3dgs 一致 | `runner_cbs.py` `Rasterizer.ascend_rasterize_splats` | `(colors [B,H,W,3], depths [B,H,W,1], None, info)`；`depths` 为 splatting 得到的逆深度；`info["weight"] [B,H,W,1]` |
| 3.7 | `meta["gaussian_ids"]` 取自 `rast_ctx.filter_outputs["dense_indices"]` | `rendering_cbs.py` | 紧凑下标 → 原始密集下标，供 `CBSADCStrategy` 使用 |

## 4. 训练流程

| # | 注意点 | 位置 | 说明 |
|---|---|---|---|
| 4.1 | **`--densify` 与 `--lc-wsr-enable` 不能同时开启**（已知限制） | `examples/gsplat/strategy/densify.py` `CBSADCStrategy` | `_prune_optimizer` 会按 N 切 `[1]` 形状的 `sigma`（原仓显式跳过）；`densify_and_split/clone` 不扩展 `features_sh`，split 后 N 不一致（原仓同样如此）。原仓默认 `densify=False`。需要组合支持时须补全 strategy 中 `features_sh`/`sigma` 的处理 |
| 4.2 | `sigma` 用单独的原生 `torch.optim.Adam`，其余参数走 `NpuFusedAdamMultiLrOptimizer` | `utils.py` `create_splats_with_optimizers` | 沿用原仓训练动态；`optimizers["sigma"]` 与其他优化器一样在 `_optimizer_step` 中统一 step |
| 4.3 | `CBSADCStrategy.initialize_state` 为位置参数且返回 `None` | `runner_cbs.py` `_init_strategy` | `initialize_state(0.01, torch.log, N, scene_scale, device)`；`strategy_state` 为 None 是正常的。该类没有 `check_sanity` |
| 4.4 | `CBSADCStrategy` 直接读 N-first 的 `means2d.grad` 与 `radii` | `runner_cbs.py` `_strategy_info` | 覆写为 `[N,2]`，不能复用 3dgs 的 adc（`SimpleNamespace(grad)`）/ generic 分支 |
| 4.5 | 非 A5 包选择 cbs 直接报错 | `rendering_cbs.py` `__init__`、`runner_cbs.py` `Rasterizer.__init__` | `has_cbs_support()` 为 False 时 `RuntimeError` |
| 4.6 | ckpt 布局 | `utils.py` `to_n_first/to_channel_first` | `features_sh` 为 N-first，不在 `_CF_PARAMS` 内，无需转换；`save_ply` 只读 `means/scales/quats/opacities/sh` |
| 4.7 | CLI 参数为 tyro 的 kebab-case | `train.py` | `--render-backend cbs`、`--lc-wsr-enable`、`--use-weight-loss`、`--if-depth-correct`、`--learnable-background`（`train.py` 旧注释中的 `--render_backend` 写法无效） |

## 5. 与 3dgs 共用的部分（改动时需同时回归 3dgs）

| 文件 | 共享内容 | 3dgs 侧影响 |
|---|---|---|
| `gauss_splat/ops/rendering.py` | `GaussianData` 新增 3 个可选字段、`ConfigData` 新增 3 个字段（均带默认值）；`_gs_to_channel_first` 转换 `view_features` | 3dgs 流水线代码未改；默认值下行为不变 |
| `gauss_splat/ops/rast_ctx.py` | 新增 `cbs_outputs` 与 `cbs_outputs_for` | 与原有 projection/filter/backward 缓冲互不影响 |
| `csrc/SphericalHarmonics*.cpp` | 通道数校验放开 | 3dgs 始终 3 通道 |
| `examples/rasterization/runner.py` | 钩子化重构（默认实现 = 原代码） | `Runner` 仅用于 3dgs，行为不变 |
| `examples/rasterization/config.py` | `render_backend` 放开；CBS 开关默认 False | 3dgs 默认 cfg 不变 |
| `examples/rasterization/utils.py` | `lc_wsr_enable` / `learnable_background` 默认关闭 | 关闭时参数集与优化器与改前一致 |

## 6. 步骤一遗留（与本阶段相关）

- `sh_preprocess` 前向 kernel 已替换为 CBS 仓的 ping-pong 双缓冲实现（host tiling UB 预算 13 floats/loop），尚需上板数值/性能回归（见测试用例 T2）。
- `cube_based_splatting` 等 cbs 专有算子尚无单测，数值验证依赖 T5 的原仓对齐。
