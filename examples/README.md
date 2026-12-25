# Atlas A2/A3/A5 3DGS 训练样例

简体中文 | [English](./README_en.md)

本目录是 Atlas A2/A3/A5 的单卡训练与评估流程。

## 环境与安装

先按[根目录 README](../README.md)完成虚拟环境、Ascend 框架和 gauss-splat 的编译安装。**推荐 CANN 9.2.0 及以上**；本文使用 CANN 9.2.0 / TorchNPU 产品版 26.2.0 / Python 3.12，具体包版本统一记录在 [constraints-cann92.txt](../constraints-cann92.txt)：`torch 2.12.0+cpu`、`torch_npu 2.12.0.post3`、`torchvision 0.27.0+cpu`。

执行顺序为“安装框架和构建依赖 → 编译并安装 gauss-splat → 安装样例依赖 → 运行样例”。完成前两步后，从仓库根目录安装样例依赖：

```bash
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu -c constraints-cann92.txt torchvision
python -m pip install -r examples/requirements.txt
python -m pip check
python -c "import torch, torch_npu, torchvision; from torchvision.ops import nms; print(torch.__version__, torch_npu.__version__, torchvision.__version__); print(nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([1.]), 0.5))"
cd examples
```

第一条命令只从 CPU 源安装 torchvision。`examples/requirements.txt` 包含 `../requirements-build.txt`，复用构建依赖及版本约束，文件中仅补充样例所需的包；已满足要求的依赖会直接复用。在 `examples/` 目录内也可执行 `python -m pip install -r requirements.txt`，但它不代替 gauss-splat 的编译装包。出现 `operator torchvision::nms does not exist` 时，为第一条安装命令增加 `--force-reinstall` 后重新自检。

默认构建不额外注入主机 C++ 头文件路径；旧环境的可选兼容处理见根目录安装说明。

数据解析使用官方 `pycolmap>=3.12.6,<5` 的 `Reconstruction` API；原 rmbrualla fork 的 `SceneManager` 不再作为依赖。COLMAP 命令行版本与 Python 包版本不同，详见根目录 README。

Linux aarch64 没有可用的 PyPI wheel，`examples/requirements.txt` 会跳过 `pycolmap`，不影响其余依赖安装。使用 COLMAP 数据训练前，请从源码编译安装 pycolmap；以下以 pycolmap 3.12.6 为例。

若此前用 pip 装过 pycolmap，请先执行 `python -m pip uninstall -y pycolmap`，避免旧包残留导致 import 到错误版本。

### Linux aarch64 源码编译安装 pycolmap（以 3.12.6 为例）

先编译并安装 COLMAP 3.12.6 本体，再构建 pycolmap：

```bash
sudo apt-get install -y git cmake ninja-build build-essential pkg-config \
  libboost-all-dev libeigen3-dev libfreeimage-dev libmetis-dev \
  libgoogle-glog-dev libgflags-dev libsqlite3-dev libceres-dev \
  libsuitesparse-dev libopenblas-dev libglew-dev libgl1-mesa-dev

git clone --branch 3.12.6 --depth 1 https://github.com/colmap/colmap.git
cmake -S colmap -B colmap/build -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF -DCUDA_ENABLED=OFF \
  -DCGAL_ENABLED=OFF -DLSD_ENABLED=OFF -DTESTS_ENABLED=OFF \
  -DDOWNLOAD_ENABLED=OFF -DBLA_VENDOR=OpenBLAS
cmake --build colmap/build -j"$(nproc)"
sudo cmake --install colmap/build

cd colmap
python -m pip install .
```

说明：Ubuntu 的 `libmkl-full-dev` 是 x86 专用，aarch64 上改用 `libopenblas-dev` 加 `-DBLA_VENDOR=OpenBLAS`；关闭 GUI/CUDA/CGAL 不影响 `Reconstruction`。默认构建隔离会自动安装 `scikit-build-core`、`pybind11`、`pybind11_stubgen`、`ruff` 等构建依赖；若离线，先手动安装这些包并加 `--no-build-isolation`。

示例固定使用 pycolmap 3.12.6；如需其他 3.x/4.x 版本，请替换 `git clone --branch` 的 tag，并确认 `Reconstruction` API 兼容。未安装 pycolmap 时，导入 `datasets.colmap`（以及依赖它的训练脚本）会直接报 `ModuleNotFoundError: No module named 'pycolmap'`，因此运行本目录样例前需先完成上述安装。

## 数据与运行

在 `examples` 目录执行：

```bash
python datasets/download_dataset.py
python train.py --data_dir data/360_v2/garden --result_dir results/garden
python train.py --data_dir data/360_v2/garden --result_dir results/garden --ckpt results/garden/ckpts/ckpt_29999_rank0.pt

# 配置 densify 高斯球数量上限
python train.py --data_dir data/360_v2/garden --result_dir results/garden --densify --max-n-gaussian 1000000

# 切换到 channel-first 布局（默认是 N-first）
python train.py --data_dir data/360_v2/garden --result_dir results/garden --is-channel-first
```

### CBS（cube-based splatting）后端

`--render-backend cbs` 切换到 CBS 渲染后端（**仅 A5**，非 A5 的 whl 启动时直接报错）。CBS 固定使用 `tile_size=16`、初始不透明度 1.0，渲染链为 SH（含视角相关 Vi）→ projection/culling → `cube_based_splatting`；对外渲染接口只有一个 `gauss_splat.Rasterizer`，由 `ConfigData.render_backend` 在内部选择 `_rasterization_cbs` / `_rasterization_3dgs` 分支。训练流程（数据、loss、优化器、ckpt、评估）与 3dgs 共用，CBS 专属的 config / 稠密化策略 / 训练钩子集中在 `cbs_style/` 包（与 `fastgs_style/` 同构）。

```bash
python train.py --render-backend cbs --data_dir data/360_v2/garden --result_dir results/garden_cbs

# 可选：开启视角相关 Vi（新增 splats 参数 features_do / features_ro / sigma）、Vi weight loss、深度修正
python train.py --render-backend cbs --lc-wsr-enable --use-weight-loss --if-depth-correct \
    --data_dir data/360_v2/garden --result_dir results/garden_cbs

# 批量：bash train_all.sh cbs
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--render-backend` | `3dgs` | `3dgs`（A2/A3/A5）或 `cbs`（A5） |
| `--lc-wsr-enable` | 关 | 创建 Vi 球谐系数 `features_do`（`[N,1,3]`，DC 初值 0.1，lr 5e-2）与 `features_ro`（`[N,24,3]`，lr 5e-2/20）及 `sigma`（单独 Adam），渲染时拼接后按当步 SH 阶数计算 Vi |
| `--use-weight-loss` | 关 | Vi weight 监督：9000 步起缓存各图深度，10000 步起计入损失 |
| `--if-depth-correct` | 关 | `vi_culling = vi * max(0, 1 - depth/sigma)` |
| `--learnable_background` | 关 | 可学习背景权重 `weight_background` |

### 参数布局开关

训练脚本默认使用 **N-first** 布局（`is_channel_first=False`）：`means/quats/scales` 为 `[N,D]`，`sh` 为 `[N,K,3]`。如需 channel-first（`[D,N]`、`[K,3,N]`），追加 `--is-channel-first`。

如果数据本身已经是 channel-first，建议直接开启 `--is-channel-first`，避免算子内部做布局转换，性能更好。

Checkpoint 始终以 N-first 规范格式保存，加载时按当前开关自动转换；PLY 导出也始终写 N-first。

## Mask 监督训练与评估

物体级 mask 监督（A5 / `clip_lastids` 后端）：

```bash
python train.py --data_dir /path/to/newplant9 --data_factor 1 \
  --result_dir results/newplant9_mask \
  --use-mask --mask-dir masks --mask-ext JPG \
  --mask-alpha-lambda 1.0 --use-random-bg --no-densify
```

- mask 文件按图片文件名去扩展名匹配：`<data_dir>/<mask_dir>/<image_stem>.<mask_ext>`；缺失 mask 的图训练时按普通图处理、评估时跳过。
- 建议使用 mask 时同时开启随机背景（`--use-random-bg`，默认开启；GT 与渲染使用同一颜色）；颜色/SSIM 只在前景计算，并对 `alpha` 加监督（`--mask-alpha-lambda`）。代码不做强制，由调用方决定。
- mask 监督支持任意 `--batch-size`；若一个 batch 内部分图缺 mask，则该 batch 整体按无 mask 处理（避免 collate key 不一致与口径混杂）。
- 评估只统计带 mask 的图，背景固定为 `--random-bg-eval-value`（默认 0.5 灰），额外输出 `PSNR_mask`、`mask_iou`、`mask_dice`（三者统一使用 GT mask）。
- A5 `clip_lastids` 下渲染会返回逐像素 `alpha`（`alpha = 1 - T_K`），反向可接收 `∂L/∂alpha`；默认 `--no-use-mask` 路径与原流程一致。

> 性能参考（newplant9，全分辨率，38469 高斯）：非 mask 训练单步性能与基线下游持平；mask 模式反向算子约 +4.6ms（VEC/SIMT bound，主要来自逐像素×逐高斯的背景色/alpha 梯度项）。

### `max_n_gaussian` 作用说明

`--max-n-gaussian`（对应 `Config.max_n_gaussian`）用于覆盖 densify Strategy 的 `cap_max`：

- 仅在 `--densify` 开启时生效。
- `max_n_gaussian > 0`：覆盖 `strategy.cap_max`；`max_n_gaussian <= 0`（默认）：沿用 Strategy 默认值（A5为6,000,000 / A2/A3为3,000,000）。

### A5 稠密化融合算子（DensifySplit）

A5（arch35）构建提供底层算子 `gauss_splat.gsplat_c.densify_split`（`aclnnDensifySplit`），可基于 clone/split 掩码一次完成 clone 复制、普通/长轴 split 子代几何计算与属性散布。当前训练样例的 densify Strategy 仍使用 torch 路径，未自动切换到该算子；直接调用方式与参数说明见 [aclnnDensifySplit](../docs/zh/kernels/aclnnDensifySplit.md)。

### 高斯球 DFX 日志说明

```text
[GS]init rank=<rank> world_size=<world_size> num_GS=<初始化点数> strategy=<策略类名|off> max_n_gaussian=<实际生效上限|off> (cfg.max_n_gaussian=<CLI原始值>)
[DENSIFY][config] rank=<rank> world_size=<world_size> strategy=<策略类名> refine=[<start>-<stop>]/<every> reset_every=<reset_every> pause_refine_after_reset=<pause> grow_grad2d=<grow_grad2d> prune_opa=<prune_opa>
[DENSIFY] rank=<rank> step=<step> strategy=<策略类名> before=<density前点数> removed=<prune+capped> added=<dup+split> net=<after-before> after=<density后点数> cap(dup=<clone数> split=<split数> prune=<常规裁剪数> capped=<硬上限裁剪数>)
[GS]step=<step> rank=<rank> num_GS=<当前点数> max_n_gaussian=<实际生效上限|off>
```

- `[GS]init`：每个 rank 训练启动时打印一次，包含 `rank/world_size`；`max_n_gaussian` 为 CLI 覆盖后的实际值，括号内保留 `cfg.max_n_gaussian` 原值；关闭 densify 时策略为 `off`。
- `strategy`：实际生效的策略类名（如 `ADCStrategy`；FastGS 流水线下为 `FastGSADCStrategy`）。
- `[DENSIFY][config]`：开启 densify 时每个 rank 打印一次，记录实际生效的 refine 窗口、周期、reset 周期和增密阈值，便于与 `adjust_steps` 后的配置核对。
- `[GS]step`：每个 rank 按 `tb_every` 周期打印，`num_GS` 为该 rank 的本地数量，用于多卡训练观察各 rank 的高斯球数量变化。
- `[DENSIFY]`：每个 rank 在每个 densify refine 步骤打印一次，`added=dup+split`（split 为净增 1），`removed=prune+capped`，`net=after-before`。
- `cap(...)`：本步 clone 复制数、split 数、常规裁剪数（不透明度/屏幕半径/尺度）和被硬上限裁掉的点数。

`train_all.sh` 用于按脚本中的场景列表批量训练（`bash train_all.sh [3dgs|cbs]`）。`rasterization/config.py` 定义训练配置，`rasterization/runner.py` 驱动 3dgs 训练与评估，`cbs_style/`（config / strategy / runner）以同一流程驱动 CBS 后端。

## 引用

```bibtex
@article{kerbl3Dgaussians,
    author={Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
    title={3D Gaussian Splatting for Real-Time Radiance Field Rendering},
    journal={ACM Transactions on Graphics},
    volume={42},
    number={4},
    year={2023}
}

@article{ye2025gsplat,
    title={gsplat: An open-source library for Gaussian splatting},
    author={Ye, Vickie and Li, Ruilong and Kerr, Justin and others},
    journal={Journal of Machine Learning Research},
    volume={26},
    year={2025}
}
```
