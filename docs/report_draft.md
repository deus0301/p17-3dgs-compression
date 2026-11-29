# Compressing 3D Gaussian Splatting with Pruning and Quantisation

**Apoorv Singhal** (1024030537), **Kritika Puri** (1024030468)
UCS532, Thapar Institute of Engineering and Technology, Patiala

## Abstract

3D Gaussian Splatting (3DGS) renders new views of a scene in real time, but its
models are large. Ours take 236 MB for one million Gaussians. We reduce this in
three steps: prune the Gaussians that contribute least to the training images,
fine-tune the rest for a short time, and store them with a different precision for
each attribute. We decode every compressed model from its file before measuring
quality, so size and quality always come from the same file. On the Mip-NeRF 360
garden and bicycle scenes, keeping 80% of the Gaussians makes the models **9.53x and
10.38x smaller, with PSNR losses of 0.005 and 0.059 dB**. Rendering is 1.07x and
1.20x as fast. Keeping 60% gives 12.81x and 13.92x compression and is 1.31x and
1.34x as fast. It still loses less than 1 dB, but LPIPS is 28% and 13% worse, and
fine detail is visibly lost. We find that PSNR alone understates the effect of
pruning, that storing distant positions exactly is essential, and that using fewer
bits for view-dependent colour works better than removing it when the model isn't
fine-tuned afterwards.

## 1. Introduction

3DGS [1] represents a scene as a large set of 3D Gaussians. Each one has a position,
scale, rotation, opacity and view-dependent colour. With spherical harmonics (SH) up
to degree 3, this takes 59 numbers, or 236 bytes in 32-bit floats. About 76% of that
is the view-dependent part of the colour (SH degrees 1 to 3), which we call `shN`.

Our goal was to design a pruning and quantisation scheme and chart its trade-off
between quality and file size. The target on both scenes was **at least 5x
compression with less than 1 dB PSNR loss**. We also compare rendering FPS before
and after compression.

We contribute:

- a complete pipeline where quality is always measured on the decoded file;
- comparisons of settings for position outliers, colour range, colour precision, SH
  degree, pruning and fine-tuning, including the ones that failed;
- results for PSNR, SSIM, LPIPS and worst-case images, which show quality loss that
  average PSNR hides.

## 2. Related work

3DGS [1] introduced real-time rendering with optimised 3D Gaussians. 3DGS-MCMC [2]
treats training as sampling and controls the number of Gaussians. We train with the
MCMC strategy in gsplat [3], with a fixed limit on the number of Gaussians.
LightGaussian [4] prunes Gaussians by their global significance and runs a recovery
step. It then distils SH to a lower degree and uses vector quantisation. Niedermayr et
al. [5] combine sensitivity-aware vector clustering with quantisation-aware training.
Lee et al. [6] use a learnable mask to reduce the number of Gaussians, a grid-based
neural field for view-dependent colour, and learned codebooks for geometry.

Our method is simpler. It quantises each value separately, with no codebooks, SH
distillation or quantisation-aware training. We haven't compared results with these
papers directly, because their training setups, Gaussian counts and evaluation
settings may differ from ours.

## 3. Method

### 3.1 Importance scores and pruning

We score each Gaussian by its total blending weight over the training images:

$$ I_i = \sum_{v \in \text{train}} \sum_{p} T_{i,v,p}\,\alpha_{i,v,p} $$

Here, *alpha* is the Gaussian's opacity at pixel *p* in view *v*, and *T* is the
amount of light that passes through the Gaussians in front of it. To calculate the
score, we give every Gaussian a colour of 1, render the image and take the gradient
of the summed image with respect to each colour. Added together, the scores should
equal the total rendered opacity. On both scenes, the ratio between them was 1.0
after rounding to four decimal places.

We keep the highest-scoring 80%, 60% or 40%. Test images aren't used for the scores.

### 3.2 Fine-tuning

After pruning, we train the remaining Gaussians for 5,000 steps, using only the
training views. The number of Gaussians stays fixed: we turn off densification,
relocation, MCMC noise and opacity resets. The loss is the same as the trainer's main
loss, 0.8 L1 + 0.2 (1 - SSIM). We leave out its opacity and scale penalties, which
help MCMC relocate Gaussians. The position learning rate starts at 10% of the
trainer's initial value, and the others start at 20%. They all decay to a tenth of
their starting value.

We also fine-tune the **unpruned** model as a control, because some improvement comes
from the extra training rather than recovery after pruning.

### 3.3 Quantisation and file format

Each attribute is quantised evenly within its range, and each channel has its own
range. The selected setting, `q8_pos16_clip_shN4`, uses:

| Attribute | Values | Bits per value | Details |
|---|---:|---:|---|
| Position | 3 | 16 | Central 99.8% range; outliers stored exactly |
| Scale (log) | 3 | 8 | Full range |
| Rotation | 4 | 8 | Normalised, with w at least 0 |
| Opacity | 1 | 8 | Quantised after the sigmoid |
| Base colour (`sh0`) | 3 | 8 | Central 99.8% range; outliers clamped |
| View-dependent colour (`shN`) | 45 | **4** | Central 99.8% range; outliers clamped |

If any of a Gaussian's three position values falls outside its range, we store its
whole position as 32-bit floats, along with its row number. The values are packed to
the exact number of bits and compressed with LZMA. A single `.p17` file holds all the
data and the header needed to decode the model. The decoder converts everything back
to 32-bit floats before rendering, so the **smaller file doesn't use less GPU memory
for the same number of Gaussians**.

## 4. Experimental setup

**Data.** We use the Mip-NeRF 360 [7] garden and bicycle scenes with gsplat's
`data_factor` set to 4. The images are 1297x840 for garden and 1236x822 for bicycle.
Every eighth image is a test view. This gives garden 161 training and 24 test views,
and bicycle 169 and 25.

**Training.** We use gsplat 1.6.0 (commit 512d366) with the MCMC strategy, up to one
million Gaussians, SH degree 3 and 30,000 steps. Both scenes reached the limit.
Everything ran on an RTX 4050 Laptop GPU with 6 GB of memory.

**Quality.** We calculate PSNR, SSIM and LPIPS [8] for each test view, then take the
average. LPIPS-Alex uses `normalize=True`. LPIPS-VGG uses `normalize=False`, which
gsplat's code says is equivalent to the official 3DGS implementation. Unless we say
otherwise, PSNR drop uses the trainer's baseline: 27.309 dB on garden and 25.600 dB
on bicycle. When we evaluate the original `.ply` files, PSNR is 0.003 dB lower. LPIPS
changes use our evaluation of these files. A negative PSNR drop means PSNR improved.

**File size.** We count every byte of the compressed file (1 MB = 1,000,000 bytes).
Compression is relative to the original 236 MB `.ply`.

**FPS.** Each run does 3 warm-up renders, then renders every test view 10 times, with
the GPU synchronised before and after timing. We run the models back to back over
three rounds and change the order each round. Each scene starts with an uncounted
run. We report the median FPS. Loading and decoding aren't included. We ran
the benchmark twice with the same script. Before the second run, we decided to use it
for the main results, whatever it showed. We also report the first run in Section 5.5.
For the second run, the laptop was plugged in and used Windows' High Performance power
plan. We didn't record these settings for the first run.

## 5. Results

### 5.1 Main results

| Scene | Model | Size (MB) | Compression | PSNR drop (dB) | SSIM | LPIPS-VGG | FPS | FPS vs original |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| garden | Original | 236.00 | 1.00x | 0.003 | 0.8547 | 0.1337 | 130.9 | 1.00x |
| garden | Quantised only | 31.17 | 7.57x | 0.071 | 0.8521 | 0.1373 | 133.0 | 1.02x |
| garden | **80% + 4-bit shN** | **24.76** | **9.53x** | **0.005** | 0.8504 | 0.1414 | **139.7** | **1.07x** |
| garden | 60% + 4-bit shN | 18.42 | 12.81x | 0.453 | 0.8308 | 0.1715 | 172.1 | 1.31x |
| bicycle | Original | 236.00 | 1.00x | 0.003 | 0.7731 | 0.2167 | 101.5 | 1.00x |
| bicycle | Quantised only | 28.46 | 8.29x | 0.170 | 0.7669 | 0.2203 | 108.5 | 1.07x |
| bicycle | **80% + 4-bit shN** | **22.74** | **10.38x** | **0.059** | 0.7682 | 0.2185 | **122.0** | **1.20x** |
| bicycle | 60% + 4-bit shN | 16.96 | 13.92x | 0.232 | 0.7527 | 0.2449 | 135.8 | 1.34x |

The quantised-only, 80% and 60% models meet the target on both scenes. Quantisation
is enough on its own; pruning makes the files smaller still and speeds up rendering.
We recommend 80%, which stays close to the original on every quality metric. Its
LPIPS-VGG is 5.8% worse on garden and 0.8% worse on bicycle.

![PSNR against size on disk](../results/final/pareto_psnr.png)

*Figure 1. PSNR and file size for all the models evaluated from disk. The shaded area
meets the target. "Fine-tuned" includes the unpruned control, and percentages show
how many Gaussians were kept. Pruning without fine-tuning is shown in Figure 2.*

Of the compressed files we tested, the fine-tuned 40%, 60%, 80% and 100% models with
4-bit `shN` form the PSNR Pareto frontier on both scenes. At 40%, garden misses the
target with a 1.317 dB loss. Bicycle meets it with a loss of 0.741 dB, but its
LPIPS-VGG is 38% worse.

### 5.2 Pruning and fine-tuning

Before quantisation, fine-tuning recovers much of the PSNR lost through pruning:

| Scene | Kept | Pruned only (dB) | After fine-tuning (dB) | Gain (dB) |
|---|---:|---:|---:|---:|
| garden | 100% | 27.306 | 27.517 | 0.211 |
| garden | 80% | 26.611 | 27.382 | 0.771 |
| garden | 60% | 24.564 | 26.930 | 2.366 |
| garden | 40% | 21.702 | 26.053 | 4.351 |
| bicycle | 100% | 25.597 | 25.736 | 0.139 |
| bicycle | 80% | 25.464 | 25.716 | 0.252 |
| bicycle | 60% | 24.528 | 25.538 | 1.010 |
| bicycle | 40% | 22.299 | 25.003 | 2.704 |

We also pruned to 20% without fine-tuning. PSNR fell to 18.206 dB on garden and
18.723 dB on bicycle, so we didn't fine-tune those models.

![PSNR before and after fine-tuning](../results/final/finetune_recovery.png)

*Figure 2. PSNR before and after fine-tuning, before quantisation.*

**The total importance kept is a poor guide to quality.** In garden, the top 60% of
Gaussians hold 95.4% of the total importance, but keeping only those lowers PSNR by
2.74 dB before fine-tuning.

**Comparison with the control.** Fine-tuning also improves the unpruned models, so
comparing only with the original makes pruning look less costly. This table compares
the final models with the uncompressed, fine-tuned 100% model:

| Kept (+ 4-bit shN) | Garden loss (dB) | Bicycle loss (dB) |
|---:|---:|---:|
| 100% | 0.083 | 0.175 |
| 80% | 0.213 | 0.195 |
| 60% | 0.661 | 0.368 |
| 40% | 1.525 | 0.877 |

The 80% and 60% models also lose less than 1 dB in this stricter comparison. For the
same fine-tuned models, adding 4-bit quantisation costs 0.061 to 0.083 dB on garden
and 0.144 to 0.175 dB on bicycle.

### 5.3 Quantisation settings

These tests use the original models, without pruning or fine-tuning. Except where the
table says otherwise, they use 16 bits for positions and 8 bits for everything else.

| Setting | Garden MB | Garden PSNR drop (dB) | Bicycle MB | Bicycle PSNR drop (dB) |
|---|---:|---:|---:|---:|
| `q8_pos16`: full ranges | 47.94 | 1.370 | 44.74 | **7.062** |
| `posclip`: handles position outliers | 49.71 | 0.016 | 47.25 | 0.126 |
| `clip`: `posclip` + limited colour range | 54.16 | 0.015 | 51.38 | 0.127 |
| `clip_shN6`: `clip` + 6-bit `shN` | 45.86 | 0.017 | 42.65 | 0.129 |
| **`clip_shN4`: `clip` + 4-bit `shN`** | **31.17** | **0.071** | **28.46** | **0.170** |
| `posclip_shN4`: `posclip` + 4-bit `shN` | 26.43 | 0.326 | 24.20 | 0.378 |
| `posclip_sh2`: `posclip` + SH degree 2 | 33.69 | 1.320 | 31.87 | 1.070 |
| `posclip_sh1`: `posclip` + SH degree 1 | 22.54 | 2.696 | 21.66 | 1.824 |

- **Position outliers are critical.** A few distant Gaussians stretch the position
  range, making every position less precise. Using the central range and storing
  outliers exactly adds 1.8 MB on garden and 2.5 MB on bicycle. It cuts the PSNR drop
  from 1.370 to 0.016 dB on garden and from 7.062 to 0.126 dB on bicycle. The effect
  is larger on bicycle, where full-range steps can be 2.25 times the median
  Gaussian's longest axis. On garden, they reach 0.57 times.
- **Colour precision matters less than SH degree.** Reducing `shN` from 8 to 4 bits
  adds 0.056 dB of loss on garden and 0.043 dB on bicycle. SH degree 2 loses more
  than 1 dB on both scenes. Compared with it, `clip_shN4` is smaller and better on
  PSNR, SSIM and both LPIPS metrics. SH degrees 1 to 3 hold only 8-9% of the colour
  energy (the sum of squared SH coefficients), so **that number doesn't predict their
  effect on image quality**. We haven't tested fine-tuning after lowering the degree.
- **Limiting the colour range matters at 4 bits, but not at 8.** At 8 bits, it changes
  PSNR by only 0.001 dB and adds 4.1-4.5 MB. At 4 bits, it recovers 0.255 dB on garden
  and 0.208 dB on bicycle, and adds 4.7 and 4.3 MB. Without it, 4-bit models still meet
  the target. But on both scenes, the fine-tuned 80% model with a limited colour range
  is smaller and has better PSNR.

### 5.4 SSIM, LPIPS and worst-case images

![SSIM and LPIPS against size on disk](../results/final/pareto_ssim_lpips.png)

*Figure 3. SSIM and LPIPS-VGG against file size. The LPIPS axis is flipped, so higher
is better in every plot.*

At 60%, PSNR drops by only 0.453 dB on garden and 0.232 dB on bicycle. However,
LPIPS-VGG gets **28.3% and 13.0% worse**, and SSIM falls by 0.024 and 0.020. At 80%,
LPIPS-VGG is 5.8% and 0.8% worse. The LPIPS-VGG frontier also includes the
quantised-only SH degree 1 model on both scenes, even though it loses 2.696 and
1.824 dB PSNR. The best model can therefore depend on the metric, so we report all
of them.

![Worst-case garden images](../results/final/visual_garden.png)

![Worst-case bicycle images](../results/final/visual_bicycle.png)

*Figure 4. Worst-case examples, chosen automatically. For each scene, we show the test
view where the 60% model loses the most PSNR compared with the original. The crop
shows where its squared error increases most.*

In the garden crop, the 60% model replaces small ivy leaves with long, blurry
streaks. The 80% model looks much closer to the original, which already blurs some of
the leaves. In the bicycle crop, the wheel spokes stay sharp in both models, but some
thin grass stems disappear or smear at 60%. These are **worst cases, not typical
results**, and this is our own visual assessment, not a user study.

PSNR loss for each test view, compared with our evaluation of the original:

| Scene | Model | Average loss (dB) | Largest loss (dB) | Views better than the original |
|---|---|---:|---:|---:|
| garden | 80% + 4-bit shN | 0.002 | 0.20 | 12 of 24 |
| garden | 60% + 4-bit shN | 0.450 | 0.87 | 0 of 24 |
| bicycle | 80% + 4-bit shN | 0.057 | 0.47 | 9 of 25 |
| bicycle | 60% + 4-bit shN | 0.229 | 0.93 | 4 of 25 |

Neither model loses more than 1 dB on any test view.

### 5.5 Rendering speed

![Rendering speed](../results/final/fps.png)

*Figure 5. Median FPS over three rounds in the second run. Black lines show the lowest
and highest FPS.*

Both runs used the same models and script. Spread is the gap between the fastest and
slowest rounds, as a share of the median FPS:

| Scene | Model | Run 1 speed | Run 2 speed (main) | Run 1 spread | Run 2 spread |
|---|---|---:|---:|---:|---:|
| garden | Original | 1.00x | 1.00x | 3.3% | 5.5% |
| garden | Quantised only | 1.01x | 1.02x | 4.5% | 7.8% |
| garden | 80% + 4-bit shN | 1.13x | 1.07x | 4.5% | 3.0% |
| garden | 60% + 4-bit shN | 1.33x | 1.31x | 3.6% | 11.6% |
| bicycle | Original | 1.00x | 1.00x | 2.6% | 4.3% |
| bicycle | Quantised only | 1.02x | 1.07x | 4.5% | 6.5% |
| bicycle | 80% + 4-bit shN | 1.12x | 1.20x | 2.3% | 7.1% |
| bicycle | 60% + 4-bit shN | 1.33x | 1.34x | 1.4% | 6.7% |

**Pruning made rendering faster in both runs.** In each run, every 80% and 60% model
was faster in all three rounds than the original was in any round. At 60%, the
speedup was similar in both runs (1.31x to 1.34x). At 80%, it varied more (1.07x to
1.20x), so we can say it was faster, but **can't give a precise speedup or say which
scene benefits more**.

**We can't claim that quantisation alone changes rendering speed.** Its median was
1.01x to 1.07x the original's, but their FPS ranges overlap on both scenes in both
runs. The largest difference was on bicycle in the second run, where the ranges
overlap by only 0.2 FPS. We wouldn't expect a speedup from quantisation alone, because
the model is converted back to full precision and has the same number of Gaussians.

The second run was noisier: its largest spread was 11.6%, compared with 4.5% in the
first. We kept it as the main result, as decided beforehand, rather than choosing
between the runs after seeing them. We don't know what caused the extra variation, and
we can't rule out different power settings in the first run.

## 6. Limitations

- **We used the test views to compare settings.** There was no separate validation
  set, so results for the chosen settings may be slightly optimistic. We report every
  setting whose quality we evaluated, not just the best ones. Future work should
  choose settings on separate validation views.
- **We tested two outdoor scenes, each trained once.** We don't know how much results
  vary between training runs, or how well they apply to indoor scenes, other image
  sizes or other Gaussian counts. We can't say whether small differences, such as
  0.005 dB, would hold up in another run.
- **The baseline has a limit of one million Gaussians.** We chose this limit for our
  6 GB GPU. Compression and quality loss could be different for larger models.
- **We didn't tune fine-tuning.** We only used one learning-rate setup and 5,000
  steps. We fine-tuned before quantisation, so training couldn't correct for
  quantisation error.
- **We didn't compare our results directly with published methods**, or try codebooks
  or quantisation-aware training.
- **FPS was only measured on one laptop, and we didn't record the power settings for
  the first run.** This makes the two runs harder to compare. FPS varied between them: at 80%, the speedup was 1.13x then 1.07x on garden, and 1.12x
  then 1.20x on bicycle. Three rounds per run are too few for precise estimates.
  FPS can change with heat and power settings. Running the models back to back in a
  changing order reduces this effect on the comparison, but doesn't remove it.
  It covers rendering only, and we didn't measure peak GPU memory use.

## 7. Conclusion

A simple pruning and quantisation pipeline met the target on both scenes. The
recommended 80% models are 9.53x and 10.38x smaller, lose no more than 0.06 dB PSNR
compared with the original, and rendered 7-20% faster across two benchmark runs. The
60% models are up to 13.92x smaller and rendered 31-34% faster, but lose fine detail
that average PSNR doesn't fully show.

Three design choices mattered most: storing position outliers exactly, using fewer
bits for view-dependent colour instead of removing SH degrees, and fine-tuning after
pruning. Next, we'd choose settings on separate validation views, then try
quantisation-aware fine-tuning and codebooks for `shN`.

## Reproducibility

Commands, versions and settings are in the [README](../README.md).
`python -m analysis.final_figures` rebuilds the charts and summary tables, and
`python -m scripts.render_compare` rebuilds the image comparisons. The result tables
come from `results/final/summary.md`, the CSVs in `results/` and
`results/final/visual_views.csv`.

## Contributions and AI use

- **Apoorv Singhal** set up the GPU environment and trained the baseline models.
  Apoorv also ran the importance scoring, pruning, fine-tuning, main encoding and
  evaluation experiments, and the final FPS tests.
- **Kritika Puri** contributed the size analysis, the compression interface, the
  `.p17` file format, the quantisation codec, the encoding script, the first set of
  codec settings and file-size results, the round-trip tests and the notes on how
  3DGS models are stored.
- **AI use:** Claude, an AI assistant, helped plan the experiments, solve setup
  problems and interpret the results. It wrote the importance, pruning, fine-tuning,
  evaluation, FPS, plotting and image-comparison scripts, the adapter that connects
  the codec to the evaluation script, the CPU requirements file and the baseline
  notes. It also ran short tests of some scripts, ran the `posclip_shN4` experiment,
  and made the final figures and image comparisons. It drafted this report and the
  README, including the visual assessment in Section 5.4, and used web searches to
  check the references. This statement covers only the work listed here, not any
  other AI use in the project.

## References

1. B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis. 3D Gaussian Splatting for
   Real-Time Radiance Field Rendering. *ACM Transactions on Graphics*, 42(4), 2023.
2. S. Kheradmand, D. Rebain, G. Sharma, W. Sun, Y.-C. Tseng, H. Isack, A. Kar,
   A. Tagliasacchi, K. M. Yi. 3D Gaussian Splatting as Markov Chain Monte Carlo.
   *Advances in Neural Information Processing Systems (NeurIPS)* 37, 2024.
3. V. Ye, R. Li, J. Kerr, M. Turkulainen, B. Yi, Z. Pan, O. Seiskari, J. Ye, J. Hu,
   M. Tancik, A. Kanazawa. gsplat: An Open-Source Library for Gaussian Splatting.
   *Journal of Machine Learning Research*, 26(34):1-17, 2025.
4. Z. Fan, K. Wang, K. Wen, Z. Zhu, D. Xu, Z. Wang. LightGaussian: Unbounded 3D
   Gaussian Compression with 15x Reduction and 200+ FPS. *NeurIPS*, 2024.
5. S. Niedermayr, J. Stumpfegger, R. Westermann. Compressed 3D Gaussian Splatting for
   Accelerated Novel View Synthesis. *CVPR*, 2024.
6. J. C. Lee, D. Rho, X. Sun, J. H. Ko, E. Park. Compact 3D Gaussian Representation
   for Radiance Field. *CVPR*, 2024.
7. J. T. Barron, B. Mildenhall, D. Verbin, P. P. Srinivasan, P. Hedman. Mip-NeRF 360:
   Unbounded Anti-Aliased Neural Radiance Fields. *CVPR*, 2022.
8. R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang. The Unreasonable
   Effectiveness of Deep Features as a Perceptual Metric. *CVPR*, pages 586-595, 2018.
