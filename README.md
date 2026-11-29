# P17: Compressing 3D Gaussian Splatting

UCS532 project by Apoorv Singhal and Kritika Puri.

## Problem

3D Gaussian Splatting (3DGS) renders new views of a scene in real time, but its
models are large: ours take 236 MB for one million Gaussians. We designed a pruning
and quantisation scheme, and charted quality against file size on two scenes. The
target was **at least 5x smaller with under 1 dB PSNR loss**, plus rendering FPS
before and after.

## Results

| Scene | Model | Size (MB) | Compression | PSNR drop (dB) | SSIM | LPIPS-VGG | FPS | Speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| garden | Original | 236.00 | 1.00x | 0.003 | 0.8547 | 0.1337 | 130.9 | 1.00x |
| garden | Quantised only | 31.17 | 7.57x | 0.071 | 0.8521 | 0.1373 | 133.0 | 1.02x |
| garden | 80% + 4-bit shN | 24.76 | 9.53x | 0.005 | 0.8504 | 0.1414 | 139.7 | 1.07x |
| garden | 60% + 4-bit shN | 18.42 | 12.81x | 0.453 | 0.8308 | 0.1715 | 172.1 | 1.31x |
| bicycle | Original | 236.00 | 1.00x | 0.003 | 0.7731 | 0.2167 | 101.5 | 1.00x |
| bicycle | Quantised only | 28.46 | 8.29x | 0.170 | 0.7669 | 0.2203 | 108.5 | 1.07x |
| bicycle | 80% + 4-bit shN | 22.74 | 10.38x | 0.059 | 0.7682 | 0.2185 | 122.0 | 1.20x |
| bicycle | 60% + 4-bit shN | 16.96 | 13.92x | 0.232 | 0.7527 | 0.2449 | 135.8 | 1.34x |

The 80% and 60% models (share of Gaussians kept) are pruned and fine-tuned for 5,000
steps. Every compressed model uses the `q8_pos16_clip_shN4` setting. PSNR drop is
relative to the trainer's final score. FPS and speed are from run 2, our main result;
run 1 is in `results/fps_run1_final.csv`. Across both runs, 80% was 7-20% faster and
60% was 31-34% faster. We can't claim that quantisation alone changes speed.

- **Quantisation alone meets the target.** Under our proposal's decision rule, this
  means **pruning isn't the main lever**. If pruning is used, we recommend keeping 80%.
- At 60%, PSNR passes but fine detail is visibly lost. LPIPS-VGG is 28.3% worse on
  garden and 13.0% worse on bicycle.

![PSNR against size on disk](results/final/pareto_psnr.png)

All results, including the settings that failed: [results/final/summary.md](results/final/summary.md)

## Important limitations

We didn't follow several parts of our proposal:

- **We compared settings on the garden and bicycle test views**, not on a separate
  development scene, so these aren't held-out results.
- We used **one seed instead of three**, so small differences may not be meaningful.
- We **didn't run the random-pruning control**, so we can't say our importance score
  beats random pruning. We also didn't complete the full identity control, report
  peak GPU memory or run every planned ablation.
- Gate 0 wasn't signed off, and gates 1-5 weren't passed. For example, the bicycle
  baseline is 0.350 dB from the published PSNR, outside our 0.3 dB limit.
- We used gsplat with MCMC and 1M Gaussians, the proposal's fallback for our 6 GB
  GPU, instead of official 3DGS. Compression is relative to these 236 MB models.

Section 7 of the report has the full comparison. `python -m analysis.proposal_checks`
reproduces its calculated numbers.

## Dataset

[Mip-NeRF 360](https://jonbarron.info/mipnerf360/)
([direct download](http://storage.googleapis.com/gresearch/refraw360/360_v2.zip), about
12 GB). We use only **garden** (161 training and 24 test views) and **bicycle** (169 and
25), with `data_factor` 4. Every eighth image is a test view. `run_all.sh` downloads the
dataset if it's missing. Datasets and checkpoints aren't stored in this repo, and
`run_all.sh` recreates the checkpoints.

## Reproduce the main table

You need Linux or WSL (we used WSL Ubuntu 22.04), an NVIDIA GPU with a driver that
supports CUDA 13.2, `curl`, `unzip` and about 50 GB of free disk space (our estimate).
`requirements.txt` lists the main Python packages, and `env/lock.txt` has every version
we used. **gsplat is built from source, so use these setup scripts** rather than
`requirements.txt` alone.

On WSL, put this in `%USERPROFILE%\.wslconfig`, then run `wsl --shutdown` in PowerShell.
The gsplat build ran out of memory without it:

```ini
[wsl2]
memory=10GB
swap=16GB
```

**1. Set up once.** For a GPU that isn't RTX 40 series, set its CUDA architecture
first, for example `export TORCH_CUDA_ARCH_LIST=8.6` for RTX 30 series:

```bash
git clone https://github.com/deus0301/p17-3dgs-compression.git
cd p17-3dgs-compression
bash env/setup_env.sh
eval "$($HOME/.local/bin/micromamba shell hook -s bash)" && micromamba activate p17
bash env/setup_trainer.sh
```

**2. Run everything:**

```bash
bash run_all.sh
```

It downloads the data, trains both baselines, then scores, prunes, fine-tunes, encodes,
evaluates and measures FPS. At the end, it prints the main table and the differences
from our reported quality and size results. Everything is saved in `~/p17/run_all`,
so `results/` isn't overwritten. If it stops, run it again: finished steps are skipped.
Set `P17_BASELINES` to reuse trained baselines, or `RUN_FPS=0` to skip FPS.

**Seeds:** 42 for baseline training (fixed in gsplat) and for fine-tuning. The seeds are
recorded in `~/p17/run_all/logs/run_all.log`.

### Hardware and runtime

All the reported results are from an RTX 4050 Laptop GPU (6 GB) on Windows 11 with WSL.

| Step | Time on our laptop |
|---|---:|
| Train both baselines (original training) | about 54 min |
| Score, prune, fine-tune, encode, evaluate and compare images (30 November rerun) | 51 min |
| Measure FPS | about 5 min |

Setup and the dataset download are extra. Our download took 37 minutes.

**What we've tested:** the 51-minute part, on the same laptop, using the original
baselines. The results closely matched the reported ones ([details](logs/README.md)).
**We haven't yet run the whole script from a fresh clone or on a second machine.**
GPU results can vary slightly, and FPS will be different on other hardware.

### Logs

[logs/README.md](logs/README.md) shows where each number comes from, and **which
original console logs weren't saved**.

## Method

1. **Train** with gsplat (MCMC strategy, 1M Gaussians, SH degree 3, 30k steps).
2. **Score** each Gaussian by its blending weight, summed over every pixel of the
   training views. **This is the same quantity EAGLES calls influence (its Eq. 7).**
3. **Prune** the lowest-scoring Gaussians, then **fine-tune** on the training views
   with a fixed Gaussian count.
4. **Encode** to one `.p17` file: 16-bit positions, 4-bit view-dependent colour
   (`shN`), 8 bits for everything else, then LZMA. Position outliers are stored exactly.
5. **Decode that file and evaluate it**, so size and quality come from the same file.

## Layout

| Path | Purpose |
|---|---|
| `run_all.sh` | Runs the whole pipeline |
| `env/`, `requirements.txt` | Setup scripts and package versions |
| `evaluate.py` | PSNR, SSIM, LPIPS, size on disk, Gaussian count and FPS |
| `p17_compression/` | `.p17` file format and codec ([details](p17_compression/README.md)) |
| `scripts/` | Scoring, pruning, fine-tuning, encoding, FPS, image comparison, seeds and main table |
| `analysis/` | Size analysis, figures, summary tables and proposal checks |
| `configs/`, `tests/` | Codec settings and round-trip tests (`python -m pytest tests -q`) |
| `results/`, `logs/` | Reported results, real logs and a guide to their sources |
| `docs/` | Baseline conventions and notes on how 3DGS models are stored |

`python -m analysis.final_figures` rebuilds the result figures and summary from `results/`.

## Credits

| What we reused | Source |
|---|---|
| gsplat 1.6.0 (commit 512d366): rasteriser, MCMC trainer, data loader, losses and PLY tools. Apache 2.0 | [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat), Ye et al., JMLR 2025 |
| 3D Gaussian Splatting | Kerbl et al., ACM TOG 2023 |
| MCMC training strategy | Kheradmand et al., NeurIPS 2024 |
| Importance score (influence) | Girish et al., EAGLES, ECCV 2024 (we wrote our own code) |
| Mip-NeRF 360 dataset | Barron et al., CVPR 2022 |
| LPIPS | Zhang et al., CVPR 2018, through [TorchMetrics](https://github.com/Lightning-AI/torchmetrics) |
| Pretrained AlexNet and VGG16 networks used by LPIPS | [torchvision](https://github.com/pytorch/vision) |
| SSIM loss used in training and fine-tuning | [fused-ssim](https://github.com/rahul-goel/fused-ssim), through gsplat |

We didn't use any pretrained 3DGS checkpoints. `requirements.txt` and `env/lock.txt`
list the other packages. The report compares our work with related compression methods.

## Contributions and AI declaration

- **Apoorv Singhal** set up the GPU environment and trained the baselines. Apoorv also
  ran the scoring, pruning, fine-tuning, main encoding and evaluation experiments, and
  the final FPS tests.
- **Kritika Puri** contributed the size analysis, compression interface, `.p17` format,
  quantisation codec, encoding script, first codec settings and file-size results,
  round-trip tests and the notes on how 3DGS models are stored.
- **AI use:** Claude, an AI assistant, helped plan the experiments, solve setup problems
  and interpret the results. It wrote the scoring, pruning, fine-tuning, evaluation, FPS,
  plotting and image-comparison scripts, the codec adapter, the CPU requirements file and
  the baseline notes. It ran short script tests and the `q8_pos16_posclip_shN4` experiment,
  and made the final figures and image comparisons. It drafted the report, README and
  slides, made a study video and checked references online. After the reported experiments,
  it wrote `run_all.sh`, the trainer setup script, the seed logging and the log guide, and
  ran the 30 November rerun. It also compared the work with our proposal and calculated the
  worst-decile and MB-per-dB results. This covers only the work listed here, not any other
  AI use in the project.

## Evaluating another codec

`evaluate.py --decoder module:function` works with any `function(path)` that returns
gsplat-format tensors; its docstring lists the names and shapes. Size counts every byte
in the file or folder. Don't name a package `compression`: Python 3.14 has a built-in
module with that name, and replacing it breaks `import torch`.
