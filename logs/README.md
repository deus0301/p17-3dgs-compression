# Logs, and where each number comes from

Every log here is an unedited copy of a real run. They contain the Linux username
in some folder paths.

| Folder | What it is |
|---|---|
| `original/train_<scene>/` | The original baseline training: console log, settings and scores |
| `original/encoding/` | CSVs saved by the original encoding runs (not console logs) |
| `rerun_2026-11-30/` | **A rerun, not the source of the reported numbers.** It's the full `run_all.sh` log and its results, starting from the original trained baselines |

## What isn't logged

**We didn't save the original console output** from scoring, pruning, fine-tuning,
encoding, evaluation, image comparison or either FPS run. Their result files are
the records, and we haven't recreated the missing logs. The original training logs
don't print the seed (gsplat's trainer sets it to 42).

## Sources

| Reported result | Original source | In the rerun log? |
|---|---|---|
| Baseline quality | `original/train_*/train.log` and `val_step29999.json` | No: the baselines were reused |
| Importance: 95.4% and the 1.0 check | No original log | Yes |
| Pruning without fine-tuning | `results/prune_only.csv` | Yes |
| Pruning with fine-tuning | `results/finetune.csv` | Yes |
| Quality and size of each model | `results/eval.csv` | Yes |
| Encoding sizes | `original/encoding/` and `results/step2/` | Yes, except lossless |
| Lossless compression (1.10x) | `results/step2/sizes.csv` | No |
| Per-view PSNR | `results/final/visual_views.csv` | No, but it's in `rerun_2026-11-30/results/` |
| FPS run 1 | `results/fps_run1_*.csv` | No: FPS was skipped |
| FPS run 2 (main result) | `results/fps_final.csv`, `results/fps_rounds.csv` | No: FPS was skipped |
| Position ranges and colour energy | `results/size_breakdown/` | No |
| MB per dB, worst decile, ratio at 1 dB, gap to published PSNR | Calculated by `python -m analysis.proposal_checks` | No |

## How the rerun compares

- It ran on the same laptop, from uncommitted code based on commit `95485c0`. It
  reused the original baselines, so **it wasn't a fresh clone, a second machine or
  a new training run**. It also skipped FPS.
- All 34 models in `eval.csv` were evaluated again. The largest differences were
  **0.002 dB PSNR and 0.01 MB** (after rounding). SSIM and LPIPS-VGG matched at the
  saved precision.
- In the main table, one quality or size value changed: the bicycle 60% PSNR drop
  was **0.234 dB, not the reported 0.232 dB**. We haven't changed the reported value.

So the rerun shows that these steps reproduce closely, but **not every reported
number traces to an original log**.
