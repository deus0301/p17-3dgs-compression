# Baseline checkpoints (garden, bicycle)

## Training settings
- gsplat 1.6.0 (commit 512d366), examples/simple_trainer.py, strategy: MCMC
- Dataset: Mip-NeRF-360, images_4 (data_factor 4), test_every 8 (every 8th image is a test view)
- SH degree 3, Gaussian cap 1,000,000 (both scenes reached the cap), 30,000 steps
- All other options at gsplat defaults (normalize_world_space = True)
- GPU: RTX 4050 Laptop, 6 GB

## Files per scene
- ckpt_29999_rank0.pt : torch.load(path)["splats"] holds the tensors below
- point_cloud_29999.ply : the same Gaussians in the standard 3DGS .ply layout
  (x,y,z, f_dc_0..2, f_rest_0..44, opacity, scale_0..2, rot_0..3)

## Tensor conventions (.pt "splats", N = 1,000,000)
| key       | shape      | stored as | to use                    |
|-----------|------------|-----------|---------------------------|
| means     | [N,3]      | xyz       | as is                     |
| quats     | [N,4]      | wxyz, not normalised | rasteriser normalises |
| scales    | [N,3]      | log       | exp()                     |
| opacities | [N]        | logit     | sigmoid()                 |
| sh0       | [N,1,3]    | DC SH coeff | colors = cat([sh0, shN], dim=1) |
| shN       | [N,15,3]   | higher-order SH (degree 1-3) |                |

Positions are in gsplat's normalised world space. Load cameras with
datasets.colmap.Parser(data_dir, factor=4, normalize=True, test_every=8) so they match.

## Baseline metrics
See results/baseline.csv. Metrics are on the test views (gsplat eval at step 29999,
LPIPS = AlexNet). FPS = render only, 3 warm-up renders, then every test view x10, CUDA-synchronised
(scripts/measure_fps.py).
