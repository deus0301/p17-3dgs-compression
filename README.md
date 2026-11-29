# p17-3dgs-compression

UCS532 P17: compressing 3D Gaussian Splatting with pruning + quantisation,
and charting PSNR vs on-disk size on Mip-NeRF-360 garden and bicycle.

Work in progress. Full reproduction commands will be added once the
pipeline runs end to end.

## Layout (planned)

| Path | Purpose |
|---|---|
| `env/` | Pinned environment files |
| `scripts/` | Setup and sanity checks |
| `train.py` | Baseline training (gsplat, MCMC, Gaussian cap) |
| `evaluate.py` | PSNR / SSIM / LPIPS, MB on disk, Gaussian count, FPS |
| `p17_compression/` | Compression interface + methods (plug new methods in here) |
| `sweep.py`, `plot_pareto.py` | Sweep configs and plot the Pareto curve |
| `results/` | Small committed results (CSV, plots) |

Datasets, checkpoints and PLY files are not committed. They live in the
WSL filesystem under `~/p17/data` and `~/p17/outputs`.
