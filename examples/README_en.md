# Atlas A2/A3/A5 3DGS Training Sample

English | [简体中文](./README.md)

This directory contains the single-card training and evaluation pipeline for Atlas A2/A3/A5.

## Environment and Installation

First follow the [root README](../README_en.md) to complete the virtual environment, Ascend framework, and gauss-splat compilation and installation. **CANN 9.2.0 or later is recommended**; this document uses CANN 9.2.0 / TorchNPU product release 26.2.0 / Python 3.12, and the exact package versions are recorded centrally in [constraints-cann92.txt](../constraints-cann92.txt): `torch 2.12.0+cpu`, `torch_npu 2.12.0.post3`, and `torchvision 0.27.0+cpu`.

The execution order is "install the framework and build dependencies → compile and install gauss-splat → install sample dependencies → run the sample". After the first two steps are complete, install the sample dependencies from the repository root:

```bash
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu -c constraints-cann92.txt torchvision
python -m pip install -r examples/requirements.txt
python -m pip check
python -c "import torch, torch_npu, torchvision; from torchvision.ops import nms; print(torch.__version__, torch_npu.__version__, torchvision.__version__); print(nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([1.]), 0.5))"
cd examples
```

The first command installs torchvision from the CPU index only. `examples/requirements.txt` includes `../requirements-build.txt`, reusing the build dependencies and version constraints, and the file lists only the packages required by the sample. Dependencies that already satisfy the requirements are reused directly. You can also run `python -m pip install -r requirements.txt` inside the `examples/` directory, but it does not replace the compilation and installation of the gauss-splat package. If `operator torchvision::nms does not exist` occurs, add `--force-reinstall` to the first installation command and rerun the self-check.

The default build does not inject additional host C++ header paths. For the optional compatibility handling for older environments, see the installation notes in the root README.

Data parsing uses the `Reconstruction` API of the official `pycolmap>=3.12.6,<5`; the `SceneManager` of the original rmbrualla fork is no longer a dependency. The COLMAP command-line version differs from the Python package version. For details, see the root README.

Linux aarch64 has no PyPI wheel available. `examples/requirements.txt` skips `pycolmap`, which does not affect the installation of the remaining dependencies. Before training with COLMAP data, compile and install pycolmap from source. The following uses pycolmap 3.12.6 as the example.

If pycolmap was previously installed with pip, run `python -m pip uninstall -y pycolmap` first to prevent leftovers of the earlier package from causing an incorrect version to be imported.

### Building and Installing pycolmap from Source on Linux aarch64 (3.12.6 as the Example)

Compile and install COLMAP 3.12.6 itself first, then build pycolmap:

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

Note: Ubuntu's `libmkl-full-dev` is x86-specific. On aarch64, use `libopenblas-dev` plus `-DBLA_VENDOR=OpenBLAS` instead. Disabling GUI/CUDA/CGAL does not affect `Reconstruction`. The default build isolation automatically installs build dependencies such as `scikit-build-core`, `pybind11`, `pybind11_stubgen`, and `ruff`. If you are offline, install these packages manually first and add `--no-build-isolation`.

The sample is pinned to pycolmap 3.12.6. For another 3.x/4.x version, replace the tag of `git clone --branch` and confirm that the `Reconstruction` API is compatible. Without pycolmap installed, importing `datasets.colmap` (and the training scripts that depend on it) fails directly with `ModuleNotFoundError: No module named 'pycolmap'`. Therefore, complete the installation above before running the sample in this directory.

## Data and Running

Run the following in the `examples` directory:

```bash
python datasets/download_dataset.py
python train.py --data_dir data/360_v2/garden --result_dir results/garden
python train.py --data_dir data/360_v2/garden --result_dir results/garden --ckpt results/garden/ckpts/ckpt_29999_rank0.pt

# Configure the upper limit of the number of Gaussians for densify
python train.py --data_dir data/360_v2/garden --result_dir results/garden --densify --max-n-gaussian 1000000

# Switch to the channel-first layout (N-first by default)
python train.py --data_dir data/360_v2/garden --result_dir results/garden --is-channel-first
```

### Parameter Layout Switch

The training script uses the **N-first** layout (`is_channel_first=False`) by default: `means/quats/scales` are `[N,D]` and `sh` is `[N,K,3]`. For channel-first (`[D,N]` and `[K,3,N]`), append `--is-channel-first`.

If the data itself is already channel-first, it is recommended that you enable `--is-channel-first` directly to avoid layout conversion inside the operators, which delivers better performance.

Checkpoints are always saved in the canonical N-first format and converted automatically on loading according to the current switch; PLY export also always writes N-first.

## Mask-Supervised Training and Evaluation

Object-level mask supervision (A5 / `clip_lastids` backend):

```bash
python train.py --data_dir /path/to/newplant9 --data_factor 1 \
  --result_dir results/newplant9_mask \
  --use-mask --mask-dir masks --mask-ext JPG \
  --mask-alpha-lambda 1.0 --use-random-bg --no-densify
```

- Mask files are matched by the image file name without the extension: `<data_dir>/<mask_dir>/<image_stem>.<mask_ext>`. Images without a mask are treated as ordinary images during training and skipped during evaluation.
- When masks are used, it is recommended that you also enable the random background (`--use-random-bg`, enabled by default; GT and rendering use the same color). Color/SSIM is computed on the foreground only, and `alpha` is supervised (`--mask-alpha-lambda`). The code does not enforce this; the caller decides.
- Mask supervision supports any `--batch-size`. If some images in a batch lack masks, the entire batch is treated as mask-free (to avoid inconsistent collate keys and mixed criteria).
- Evaluation counts only the images with masks, with the background fixed to `--random-bg-eval-value` (0.5 gray by default), and additionally outputs `PSNR_mask`, `mask_iou`, and `mask_dice` (all three use the GT mask).
- On A5 `clip_lastids`, rendering returns per-pixel `alpha` (`alpha = 1 - T_K`) and the backward pass accepts `∂L/∂alpha`; the default `--no-use-mask` path is consistent with the original pipeline.

> Performance reference (newplant9, full resolution, 38469 Gaussians): the per-step performance of non-mask training stays on par with the downstream baseline; in mask mode, the backward operator costs about +4.6ms (VEC/SIMT bound, mainly from the per-pixel×per-Gaussian background color/alpha gradient terms).

### Purpose of `max_n_gaussian`

`--max-n-gaussian` (which corresponds to `Config.max_n_gaussian`) overrides `cap_max` of the densify Strategy:

- Takes effect only when `--densify` is enabled.
- `max_n_gaussian > 0`: overrides `strategy.cap_max`. `max_n_gaussian <= 0` (the default): keeps the Strategy default (6,000,000 for A5 / 3,000,000 for A2/A3).

### Gaussian Sphere DFX Log Description

```text
[GS]init rank=<rank> world_size=<world_size> num_GS=<*number of initialized points*> strategy=<*strategy class name*|off> max_n_gaussian=<*effective upper limit*|off> (cfg.max_n_gaussian=<*raw CLI value*>)
[DENSIFY][config] rank=<rank> world_size=<world_size> strategy=<*strategy class name*> refine=[<start>-<stop>]/<every> reset_every=<reset_every> pause_refine_after_reset=<pause> grow_grad2d=<grow_grad2d> prune_opa=<prune_opa>
[DENSIFY] rank=<rank> step=<step> strategy=<*strategy class name*> before=<*point count before densify*> removed=<prune+capped> added=<dup+split> net=<after-before> after=<*point count after densify*> cap(dup=<*clone count*> split=<*split count*> prune=<*regular prune count*> capped=<*hard-cap prune count*>)
[GS]step=<step> rank=<rank> num_GS=<*current point count*> max_n_gaussian=<*effective upper limit*|off>
```

- `[GS]init`: printed once when training starts on each rank, including `rank/world_size`. `max_n_gaussian` is the actual value after the CLI override, and the value in parentheses preserves the original `cfg.max_n_gaussian` value; when densify is disabled, the strategy is `off`.
- `strategy`: the name of the strategy class actually in effect (for example, `ADCStrategy`; `FastGSADCStrategy` under the FastGS pipeline).
- `[DENSIFY][config]`: printed once per rank when densify is enabled. It records the effective refine window, period, reset period, and densification thresholds, so they can be checked against the configuration after `adjust_steps`.
- `[GS]step`: printed by each rank every `tb_every` period. `num_GS` is the local count of that rank, used to observe the Gaussian sphere count changes of each rank in multi-card training.
- `[DENSIFY]`: printed once by each rank at every densify refine step. `added=dup+split` (a split contributes a net increase of 1), `removed=prune+capped`, and `net=after-before`.
- `cap(...)`: the clone count, split count, regular prune count (opacity/screen radius/scale), and the number of points pruned by the hard cap in this step.

`train_all.sh` runs batch training over the scene list in the script. `rasterization/config.py` defines the training configuration, and `rasterization/runner.py` drives training and evaluation.

## Citation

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
