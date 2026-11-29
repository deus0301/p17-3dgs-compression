# p17-3dgs-compression

UCS532 P17: compressing 3D Gaussian Splatting (3DGS) with pruning and
quantisation, and charting quality against file size on the Mip-NeRF 360
garden and bicycle scenes.

## Results

The target was **at least 5x smaller with under 1 dB PSNR loss**, plus rendering
FPS before and after. It was met on both scenes. The original models are 236 MB each.

| Scene | Model | Size | Compression | PSNR drop | LPIPS-VGG change | FPS vs original |
|---|---|---:|---:|---:|---:|---:|
| garden | **80% + 4-bit shN** | 24.76 MB | **9.53x** | 0.005 dB | +5.8% | 1.07x |
| garden | 60% + 4-bit shN | 18.42 MB | 12.81x | 0.453 dB | +28.3% | 1.31x |
| bicycle | **80% + 4-bit shN** | 22.74 MB | **10.38x** | 0.059 dB | +0.8% | 1.20x |
| bicycle | 60% + 4-bit shN | 16.96 MB | 13.92x | 0.232 dB | +13.0% | 1.34x |

"80%" and "60%" are the share of Gaussians kept. The models are pruned, fine-tuned
for 5,000 steps, then saved with the `q8_pos16_clip_shN4` setting. LPIPS is a
perceptual error, so lower is better. 60% meets the PSNR target but visibly loses
fine detail, so 80% is the recommended model. FPS varies between runs: in an earlier
run of the same benchmark, 80% was 1.13x (garden) and 1.12x (bicycle) the original's
speed, and 60% was 1.33x on both. The summary below includes both runs.

![PSNR against size on disk](results/final/pareto_psnr.png)

- All results, including the settings that failed: [results/final/summary.md](results/final/summary.md)
- Report draft, including limitations: [docs/report_draft.md](docs/report_draft.md)

## Method

1. **Train** with gsplat (MCMC strategy, 1M Gaussians, SH degree 3, 30k steps).
2. **Score** each Gaussian by its blending weight, summed over every pixel of the
   training views (`scripts/importance.py`).
3. **Prune** the lowest-scoring Gaussians, then **fine-tune** on the training
   views with a fixed Gaussian count (`scripts/finetune.py`).
4. **Encode** to one `.p17` file (`p17_compression/`): 16-bit positions, 4-bit
   view-dependent colour (`shN`), 8 bits for everything else, then LZMA. Ranges
   ignore the most extreme 0.1% at each end for positions and colours. Positions
   outside their range are stored exactly.
5. **Decode from that file and evaluate** (`evaluate.py`), so size and quality
   come from the same file.

## Layout

| Path | Purpose |
|---|---|
| `env/` | Environment setup and pinned versions |
| `evaluate.py` | PSNR, SSIM, LPIPS (Alex and VGG), size on disk, Gaussian count, FPS |
| `p17_compression/` | `.p17` file format and codec ([details](p17_compression/README.md)) |
| `scripts/importance.py` | Importance scores |
| `scripts/prune_test.py` | Pruning without fine-tuning |
| `scripts/finetune.py` | Pruning, then fine-tuning |
| `scripts/encode_configs.py` | Encodes models with the settings in `configs/` |
| `scripts/fps_benchmark.py` | Final FPS comparison |
| `scripts/measure_fps.py` | FPS of one checkpoint (used for `baseline.csv`) |
| `scripts/render_compare.py` | Worst-case image comparisons |
| `analysis/` | Size analysis, final figures and summary tables |
| `tests/` | Codec round-trip tests |
| `results/` | Result CSVs, figures and tables |
| `docs/` | Baseline conventions, notes and the report draft |

Datasets, checkpoints, PLY files and `.p17` files aren't in git. They live in the
WSL file system under `~/p17`.

## Reproducing the results

Tested on Windows 11 with WSL Ubuntu 22.04 and an RTX 4050 Laptop GPU (6 GB).
Run everything in Ubuntu, from the repo root unless a step says otherwise.
**These steps overwrite the CSVs in `results/`**, so use a separate branch or
clone. Training on a GPU isn't exactly repeatable, so expect small differences
if you retrain.

### 1. Set up the environment

Give WSL enough memory to build gsplat. Put this in `%USERPROFILE%\.wslconfig`,
then run `wsl --shutdown` in PowerShell:

```ini
[wsl2]
memory=10GB
swap=16GB
```

Build the environment, then activate it (do this in every new terminal):

```bash
bash env/setup_env.sh
eval "$($HOME/.local/bin/micromamba shell hook -s bash)" && micromamba activate p17
pip install pytest==9.2.0   # only needed for the tests
```

Install the packages gsplat's trainer needs. Its own requirements would replace
our PyTorch version, so those lines are left out. The CUDA packages must be
built against the PyTorch that's already installed:

```bash
cd ~/p17/src/gsplat/examples
grep -vE '^(torch|torchvision|torchmetrics)==|fused-ssim|fused-bilagrid|ppisp' requirements.txt > ~/p17/req-plain.txt
grep -E 'fused-ssim|fused-bilagrid|ppisp' requirements.txt > ~/p17/req-cuda.txt
pip install -r ~/p17/req-plain.txt
export CUDA_HOME="$CONDA_PREFIX" TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=1
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
pip install --no-build-isolation -r ~/p17/req-cuda.txt
python -c "import torch, gsplat; print(torch.__version__, torch.cuda.is_available())"   # 2.15.0+cu132 True
```

`TORCH_CUDA_ARCH_LIST=8.9` is for RTX 40-series GPUs. For another GPU, change it
here and in `env/setup_env.sh`. `env/lock.txt` has the exact version of every
package we used.

### 2. Download the data and train

The download is about 12 GB and needs `unzip` (`sudo apt install unzip`):

```bash
cd ~/p17/src/gsplat/examples
python datasets/download_dataset.py --dataset mipnerf360
mkdir -p ~/p17/outputs
for s in garden bicycle; do
  python simple_trainer.py mcmc --data-dir data/360_v2/$s --data-factor 4 --test-every 8 \
    --result-dir ~/p17/outputs/$s --max-steps 30000 --sh-degree 3 \
    --strategy.cap-max 1000000 --save-ply --disable-viewer
done
```

`results/baseline.csv` was filled in by hand. Quality comes from
`~/p17/outputs/<scene>/stats/val_step29999.json`, size from the `.ply` file, and
FPS from `scripts/measure_fps.py`. If you retrain, update it before continuing.
It's the reference for `psnr_drop`, `compression` and the target.

### 3. Score, prune and fine-tune

Go back to the repo root. Fine-tuning takes about 30 minutes:

```bash
for s in garden bicycle; do
  python scripts/importance.py --ckpt ~/p17/outputs/$s/ckpts/ckpt_29999_rank0.pt \
    --data-dir ~/p17/src/gsplat/examples/data/360_v2/$s --out ~/p17/outputs/scores/$s/importance.npy
done
python scripts/prune_test.py --scores ~/p17/outputs/scores
python scripts/finetune.py --scores ~/p17/outputs/scores
```

The check printed by `importance.py` should be close to 1.0.

### 4. Encode

Run steps 4 and 5 in the same terminal, because they share variables. Run these as
modules (`python -m ...`). `encode_configs` writes its own
`sizes.csv`, where `ratio` compares each file with the model it was made from.
For pruned models, use `compression` from `results/eval.csv`, which compares
with the original 236 MB model:

```bash
python -m pytest tests -q
O=~/p17/outputs
C=q8_pos16_clip_shN4
# Original models: the settings reported in results/eval.csv
python -m scripts.encode_configs --configs configs/step2_size_check.json --out $O/step2 \
  --ckpt garden=$O/garden/ckpts/ckpt_29999_rank0.pt --ckpt bicycle=$O/bicycle/ckpts/ckpt_29999_rank0.pt \
  --only q8_pos16 q8_pos16_posclip q8_pos16_clip q8_pos16_posclip_sh2 q8_pos16_posclip_sh1 \
         q8_pos16_clip_shN6 q8_pos16_clip_shN4 q8_pos16_posclip_shN4
# Fine-tuned models
for k in 100 80 60 40; do
  python -m scripts.encode_configs --configs configs/step2_size_check.json --out $O/step3/keep$k --only $C \
    --ckpt garden=$O/finetune/garden/keep$k/ckpt.pt --ckpt bicycle=$O/finetune/bicycle/keep$k/ckpt.pt
done
```

### 5. Evaluate

The first run downloads the LPIPS weights (VGG16 is about 528 MB). Each model gets
one row in `results/eval.csv`. Running it again with the same scene and name
replaces that row, so keep the `--name` options:

```bash
D=p17_compression.codec:decode
for s in garden bicycle; do
  python evaluate.py --scene $s --input $O/$s/ply/point_cloud_29999.ply --name baseline_ply
  python evaluate.py --scene $s --input $O/step2/$s --batch --decoder $D
  for k in 100 80 60 40; do
    python evaluate.py --scene $s --input $O/finetune/$s/keep$k/point_cloud.ply --name finetuned_keep$k
    python evaluate.py --scene $s --input $O/step3/keep$k/$s/$C.p17 --name keep${k}_ft_$C --decoder $D
  done
done
```

### 6. Measure FPS and make the figures

Plug in the laptop and close other GPU apps before measuring FPS (about 5 minutes):

```bash
python scripts/fps_benchmark.py
python -m scripts.render_compare
python -m analysis.final_figures
```

For final FPS, use `results/fps_final.csv`. `fps_run1_final.csv` and
`fps_run1_rounds.csv` are from our first run, kept for comparison. The FPS in `eval.csv` and
`baseline.csv` comes from single runs at different times, so don't use it to
compare models.

## Evaluating another codec

`evaluate.py --decoder module:function` works with any `function(path)` that
returns gsplat-format tensors. The docstring at the top of `evaluate.py` lists
their names and shapes. Size counts every byte in the file or folder, so
anything the decoder needs for that model must be stored there.

Don't name a package in this repo `compression`. Python 3.14 has a built-in
module with that name, and replacing it breaks `import torch`.
