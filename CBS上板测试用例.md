# CBS 上板测试用例

> 环境：Atlas A5（Ascend 950）+ 配套 CANN，`gauss-splat_fork_cbs2.0` 已按 README 编译安装 A5 whl。
> 约定：`REPO=<gauss-splat_fork_cbs2.0 绝对路径>`；`cd $REPO/examples` 下执行训练类用例；数据集已通过 `python datasets/download_dataset.py` 下载到 `examples/data/360_v2/`。
> 单元测试按 README《测试》约定在仓库外执行（避免导入源码目录）。

---

## 0. 构建与安装（前置）

```bash
cd $REPO && source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh --python=3.12 --a5
python -m pip install --no-deps --force-reinstall dist/*.whl
python -c "import gauss_splat; print('has_cbs =', gauss_splat.has_cbs_support(), '| arch35 =', gauss_splat.gsplat_c.use_arch35)"
```

**通过标准**：编译无错误；`has_cbs = True`、`arch35 = True`；`python -c "from gauss_splat import RasterizerCBS"` 成功。

---

## 1. 用例总览

| 编号 | 用例 | 目的 | 类型 | 优先级 |
|---|---|---|---|---|
| T1 | SH 单测（含 1 通道） | 验证 `SphericalHarmonics*` 封装放开通道数后 3 通道不变、1 通道正确 | 单测 | P0 |
| T2 | `sh_preprocess` 单测 | 验证 ping-pong kernel 同步后数值正确、可重复调用 | 单测 | P0 |
| T3 | 3dgs 算子/渲染单测 | 共享类型、SH 封装改动不回归 3dgs | 单测 | P0 |
| T4 | CBS 单步前向 + 反向冒烟 | 渲染链跑通，形状/有限性/梯度正确 | 脚本 | P0 |
| T5 | CBS 与原仓数值对齐 | 前向输出、反向梯度与 `cann-recipes-spatial-intelligence` 一致 | 脚本 | P0 |
| T6 | CBS 训练冒烟 | `train.py --render-backend cbs` 可拉起，loss 下降 | 端到端 | P0 |
| T7 | WSR / weight loss / 深度修正开关 | 三项可选功能各自生效且不产生 NaN | 端到端 + 脚本 | P1 |
| T8 | CBS densify（不开 WSR） | 致密化在 CBS 后端可用 | 端到端 | P1 |
| T9 | 守卫 | C>1、非 A5 包的报错 | 脚本 | P1 |
| T10 | eval / perf 模式 | CBS ckpt 评估与性能采集路径可用 | 端到端 | P1 |
| T11 | 3dgs 训练回归 | 默认参数训练与改动前一致 | 端到端 | P0 |
| T12 | CBS 完整训练（可选） | 单场景 30k 步指标与原仓同配置一致 | 端到端 | P2 |

---

## 2. 单元测试

### T1 SH 单测（含 1 通道）

```bash
REPO=<...>; cd /tmp
python "$REPO/tests/ops/test_spherical_harmonics.py"
python "$REPO/tests/ops/test_spherical_harmonics_bwd.py"
```

**通过标准**：全部 `ok`。重点确认新增用例 `test_spherical_harmonics_single_channel`（0~3 阶，1 通道输出 `[B,1,N]`，与 CPU 参考及 3 通道结果的通道 0 一致）和 `test_spherical_harmonics_bwd_single_channel`（`v_coeffs [B,k,1,N]`、`v_dirs` 与"其余通道为 0 的 3 通道运行"一致）通过；原有 3 通道用例结果不变。

### T2 `sh_preprocess` 单测

```bash
python "$REPO/tests/ops/test_sh_preprocess.py"
```

**通过标准**：`ok`（前向 `rays_d` 与参考一致、反向 `v_means`/`v_camtoworlds` 一致；kernel 已换为 ping-pong 双缓冲实现）。

### T3 3dgs 算子/渲染单测

```bash
cd /tmp
python -m pytest -v "$REPO/tests/ops/test_rasterization.py" "$REPO/tests/ops/test_projection_3dgs_forward.py" \
    "$REPO/tests/ops/test_projection_3dgs_bwd.py" "$REPO/tests/ops/test_gaussian_filter.py"
```

**通过标准**：全部 passed。`test_rasterization.py` 覆盖 `Rasterizer.rasterize` 全链路（含 `GaussianData/ConfigData` 新字段默认值路径、SH 3 通道、projection、filter、反向）。

---

## 3. CBS 单步前向 + 反向冒烟（T4）

保存为 `$REPO/examples/cbs_smoke.py` 后执行 `python cbs_smoke.py`。

```python
import torch, torch_npu
from datasets.colmap import Dataset, Parser
from rasterization.config import Config
from rasterization.utils import create_splats_with_optimizers
from rasterization.runner_cbs import Rasterizer, RunnerCBS
from gauss_splat import CameraData

torch.manual_seed(0)
dev = "npu:0"
parser = Parser(data_dir="data/360_v2/garden", factor=4, normalize=True, test_every=8)
data = Dataset(parser, split="train")[0]
splats, optimizers = create_splats_with_optimizers(
    parser, device=dev, is_channel_first=True, init_opacity=1.0,
    scene_scale=parser.scene_scale * 1.1, lc_wsr_enable=True)
cfg = Config(render_backend="cbs", lc_wsr_enable=True, is_channel_first=True)
r = RunnerCBS.__new__(RunnerCBS); r.cfg = cfg
config = RunnerCBS._config_data(r, sh_degree=3, render_mode="RGB")
assert config.tile_size == 16 and config.render_backend == "cbs"
camera = CameraData(width=data["image"].shape[1], height=data["image"].shape[0],
                    w2c=torch.linalg.inv(data["camtoworld"][None].to(dev)), ks=data["K"][None].to(dev))
ras = Rasterizer(cfg)
torch.npu.synchronize()
colors, depths, alphas, info = ras.ascend_rasterize_splats(splats, camera, config)
torch.npu.synchronize()
H, W = camera.height, camera.width
assert colors.shape == (1, H, W, 3) and depths.shape == (1, H, W, 1) and alphas is None
assert info["weight"].shape == (1, H, W, 1) and info["proj_filter"].shape == (1, 1, splats["means"].shape[1])
for name, t in [("colors", colors), ("depths", depths), ("weight", info["weight"])]:
    assert torch.isfinite(t).all(), f"{name} has non-finite values"
assert 0 < info["gaussian_ids"].numel() <= splats["means"].shape[1]
print("cnt =", info["gaussian_ids"].numel(), "| colors mean", colors.mean().item())
loss = colors.mean() + info["weight"].mean()
loss.backward()
torch.npu.synchronize()
for k in ("means", "quats", "scales", "opacities", "sh", "features_sh", "sigma"):
    g = splats[k].grad
    assert g is not None and torch.isfinite(g).all(), f"{k}.grad invalid"
assert splats["features_sh"].grad[:, 1:, :].abs().sum() == 0          # 仅通道 0 参与计算
assert splats["features_sh"].grad[:, 16:, :].abs().sum() == 0         # 3 阶只用前 16 个系数
print("backward OK | |grad| means", splats["means"].grad.norm().item(),
      "| sigma", splats["sigma"].grad.item(), "| features_sh", splats["features_sh"].grad.norm().item())
```

**通过标准**：无断言失败；`cnt` 在合理范围（garden 初始 ~3 万点时通常为数千到数万）；所有梯度有限；`features_sh` 仅 `[:, :16, 0]` 非零；`sigma.grad` 非零。

---

## 4. CBS 与原仓数值对齐（T5）

### 4.1 fork 侧：保存输入与输出

在 T4 脚本末尾追加（同一 `splats`/`camera`）：

```python
torch.save({"splats": {k: v.detach().cpu() for k, v in splats.items()},
            "camtoworld": data["camtoworld"].cpu(), "K": data["K"].cpu(),
            "width": camera.width, "height": camera.height}, "/tmp/cbs_inputs.pt")
torch.save({"colors": colors.detach().cpu(), "depths": depths.detach().cpu(),
            "weight": info["weight"].detach().cpu(), "gaussian_ids": info["gaussian_ids"].cpu(),
            "grads": {k: splats[k].grad.detach().cpu() for k in splats}}, "/tmp/cbs_fork_out.pt")
```

### 4.2 原仓侧：同一输入跑一步

在 `cann-recipes-spatial-intelligence/algorithms/gaussian_splatting` 下（已安装 `meta_gauss_render` 的 A5 whl）保存为 `align_ref.py`，执行 `python align_ref.py`：

```python
import torch, torch_npu
from rasterization.config import Config
from rasterization.utils import create_splats_with_optimizers
from rasterization.rasterizer import Rasterizer
from datasets.colmap import Parser

dev = "npu:0"
inp = torch.load("/tmp/cbs_inputs.pt", weights_only=False)
parser = Parser(data_dir="data/360_v2/garden", factor=4, normalize=True, test_every=8)
splats, _ = create_splats_with_optimizers(parser, init_type="sfm", init_opacity=1.0,
                                          scene_scale=parser.scene_scale * 1.1, sh_degree=3,
                                          device=dev, learnable_background=False, lc_wsr_enable=True,
                                          is_channel_first=True)     # 原仓 Config 默认：LC_WSR_ENABLE=True、channel-first
for k, v in inp["splats"].items():
    assert splats[k].shape == v.shape, (k, splats[k].shape, v.shape)   # 同一数据集/factor → 同一 N
    splats[k].data.copy_(v.to(dev))                                    # 只拷数据，保留已注册的梯度 hook
cfg = Config()
ras = Rasterizer(cfg)
cam = (inp["camtoworld"][None].to(dev), inp["K"][None].to(dev), "RGB")
colors, depths, info = ras.ascend_rasterize_splats(cam=cam, size=(inp["width"], inp["height"]),
                                                   tile_size=16, active_sh_degree=3, splats=splats)
(colors.mean() + info["weight"].mean()).backward()
torch_npu.npu.synchronize()
torch.save({"colors": colors.detach().cpu(), "depths": depths.detach().cpu(),
            "weight": info["weight"].detach().cpu(), "gaussian_ids": info["gaussian_ids"].cpu(),
            "grads": {k: splats[k].grad.detach().cpu() for k in splats}}, "/tmp/cbs_ref_out.pt")
```

> 原仓 `Config.is_channel_first=True`，与 fork 侧 `--is-channel-first` 对应；原仓固定 `LC_WSR_ENABLE=True`、`tile_size=16`、`use_tightest_culling=False`、`use_approximate_bwd=True`，因此 fork 侧必须开启 `--lc-wsr-enable` 且保持 cube 开关为默认值。

### 4.3 比较

```python
import torch
a = torch.load("/tmp/cbs_ref_out.pt", weights_only=False)   # 原仓
b = torch.load("/tmp/cbs_fork_out.pt", weights_only=False)  # fork
for k in ("colors", "depths", "weight"):
    print(k, torch.allclose(a[k], b[k], rtol=1e-4, atol=1e-5), (a[k] - b[k]).abs().max().item())
print("gaussian_ids equal:", torch.equal(a["gaussian_ids"], b["gaussian_ids"]))
for k in a["grads"]:
    if a["grads"][k] is None or b["grads"][k] is None: continue
    print(k, torch.allclose(a["grads"][k], b["grads"][k], rtol=1e-3, atol=1e-5), (a["grads"][k] - b["grads"][k]).abs().max().item())
```

**通过标准**：`colors/depths/weight` `allclose`（rtol 1e-4，atol 1e-5）；`gaussian_ids` 完全一致；各参数梯度 `allclose`（rtol 1e-3，atol 1e-5；原子累加顺序导致的微小差异可接受）。
**失败排查顺序**：① `gaussian_ids`/`cnt` 不一致 → projection/filter 阶段（检查 `vi`、`sigma`、`if_depth_correct`、`support_features`）；② 前向一致但梯度不一致 → cube backward（检查 `use_approximate_bwd=True`、`alpha_max/grad_abs` 缓冲）；③ 仅 Vi 相关梯度不一致 → `features_sh` 通道/阶数。

---

## 5. 端到端用例

### T6 CBS 训练冒烟

```bash
cd $REPO/examples
ASCEND_RT_VISIBLE_DEVICES=0 python train.py --render-backend cbs --is-channel-first \
    --data_dir data/360_v2/garden --result_dir results/cbs_smoke --max_steps 20 --eval_steps -1
```

**通过标准**：20 步内 loss 为有限值并整体下降；日志 `[GS]init ... strategy=off`；无 cbs 算子报错。

### T7 WSR / weight loss / 深度修正

```bash
# 三项全开，20 步
ASCEND_RT_VISIBLE_DEVICES=0 python train.py --render-backend cbs --is-channel-first \
    --lc-wsr-enable --use-weight-loss --if-depth-correct \
    --data_dir data/360_v2/garden --result_dir results/cbs_wsr --max_steps 20 --eval_steps -1
# weight loss 调度单检（CPU 即可，不需要 NPU）
python - <<'EOF'
import torch
from rasterization.config import Config
from rasterization.runner_cbs import RunnerCBS
r = RunnerCBS.__new__(RunnerCBS); r.device = "cpu"
r.cfg = Config(render_backend="cbs", use_weight_loss=True)
base = torch.tensor(1.0); info = {"weight": torch.rand(1, 8, 8, 1) + 0.5}; depths = torch.rand(1, 8, 8, 1) + 0.5; cam = {}
assert RunnerCBS._extra_loss(r, base, depths, info, 9000, torch.tensor([3]), cam).item() == 1.0 and cam == {}
assert RunnerCBS._extra_loss(r, base, depths, info, 9500, torch.tensor([3]), cam).item() == 1.0 and 3 in cam   # 缓存深度
assert RunnerCBS._extra_loss(r, base, depths, info, 10500, torch.tensor([3]), cam).item() != 1.0                # 计入损失
r.cfg = Config(render_backend="cbs", use_weight_loss=False)
assert RunnerCBS._extra_loss(r, base, depths, info, 10500, torch.tensor([3]), cam).item() == 1.0
print("weight loss schedule OK")
EOF
```

**通过标准**：训练 loss 有限；`cfg.yml` 中 `lc_wsr_enable/use_weight_loss/if_depth_correct: true`；调度单检通过。>10000 步的实际 weight loss 生效由 T12 覆盖。

### T8 CBS densify（不开 WSR）

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python train.py --render-backend cbs --is-channel-first --densify \
    --data_dir data/360_v2/garden --result_dir results/cbs_densify --max_steps 5200 --eval_steps -1
```

**通过标准**：日志 `[DENSIFY][config] ... strategy=cbs_adc refine=[3000-5000]/100`；3000~5000 步间出现 `[DENSIFY]` 记录且 `num_GS` 变化；无形状错误。（**不要**与 `--lc-wsr-enable` 同开，见《CBS适配注意事项》4.1。）

### T9 守卫

```bash
python - <<'EOF'
import torch, gauss_splat
from gauss_splat import RasterizerCBS, CameraData, ConfigData, GaussianData
r = RasterizerCBS()
gs = GaussianData(means=torch.randn(3, 8), quats=torch.randn(4, 8), scales=torch.randn(3, 8),
                  opacities=torch.randn(8), features_dc=torch.randn(1, 3, 8), features_sh=torch.randn(15, 3, 8))
cam2 = CameraData(width=16, height=16, w2c=torch.eye(4).unsqueeze(0).repeat(2, 1, 1), ks=torch.eye(3).unsqueeze(0).repeat(2, 1, 1))
try:
    r.rasterize(gs, cam2, ConfigData(tile_size=16, channel_first=True, render_backend="cbs")); raise SystemExit("C>1 not rejected")
except ValueError as e:
    print("C>1 guard OK:", e)
EOF
```

非 A5 守卫：安装 A2/A3 whl 后执行 `python -c "from gauss_splat import RasterizerCBS; RasterizerCBS()"`，预期 `RuntimeError: CBS backend requires an A5 (arch35) build ...`；`python train.py --render-backend cbs ...` 同样在启动时报错。

### T10 eval / perf 模式

```bash
CKPT=$(ls results/cbs_smoke/ckpts/*.pt | head -1)
ASCEND_RT_VISIBLE_DEVICES=0 python train.py --render-backend cbs --is-channel-first --data_dir data/360_v2/garden \
    --result_dir results/cbs_smoke --ckpt $CKPT                                   # 仅评估
ASCEND_RT_VISIBLE_DEVICES=0 python train.py --render-backend cbs --is-channel-first --data_dir data/360_v2/garden \
    --result_dir results/cbs_smoke --ckpt $CKPT --perf_steps 3                     # 前向+反向性能采集
```

**通过标准**：评估输出 `PSNR/SSIM/LPIPS` 与 `[E2E]` 耗时；perf 模式打印 `[perf_bwd] step ... done`，`profiling/` 下生成 trace。

### T11 3dgs 训练回归

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python train.py --data_dir data/360_v2/garden --result_dir results/3dgs_reg --max_steps 500 --eval_steps -1
```

**通过标准**：与改动前 whl 同配置 500 步的 `stats/train_step*_rank0.json` / tb `train/loss` 对齐（相对误差 < 1%，kernel 未变时应完全一致）；`tests/ops` 既有用例全部通过（T3）。

### T12 CBS 完整训练（可选）

```bash
bash train_all.sh cbs          # 或单场景：
ASCEND_RT_VISIBLE_DEVICES=0 python train.py --render-backend cbs --is-channel-first --lc-wsr-enable --use_weight-loss \
    --data_dir data/360_v2/garden --result_dir results/cbs_garden
```

**通过标准**：30k 步跑通（含 10000 步后 weight loss 生效、eval 指标输出）；PSNR/SSIM 与原仓同配置（`train_all.sh` 默认参数）一致。
