# File sizes per setting (measured on disk)

Ratio is against the 236 MB float32 baseline. Quality (PSNR) is not measured here: that needs rendering on the GPU.

| Setting | garden MB | garden ratio | bicycle MB | bicycle ratio |
|---|---:|---:|---:|---:|
| lossless_lzma | 215.1 | 1.10x | 215.2 | 1.10x |
| lossless_deflate | 218.6 | 1.08x | 218.9 | 1.08x |
| f16_all | 104.4 | 2.26x | 103.2 | 2.29x |
| q8_pos16 | 47.9 | 4.92x | 44.7 | 5.28x |
| q8_pos16_posclip | 49.7 | 4.75x | 47.2 | 4.99x |
| q8_pos16_clip | 54.2 | 4.36x | 51.4 | 4.59x |
| q8_pos16_posclip_sh2 | 33.7 | 7.00x | 31.9 | 7.41x |
| q8_pos16_posclip_sh1 | 22.5 | 10.47x | 21.7 | 10.90x |
| q8_pos16_posclip_sh0 | 15.8 | 14.90x | 15.3 | 15.39x |
| q8_pos16_clip_shN6 | 45.9 | 5.15x | 42.6 | 5.53x |
| q8_pos16_clip_shN4 | 31.2 | 7.57x | 28.5 | 8.29x |

## Reconstruction error, garden (sanity check, not image quality)

| Setting | position RMSE | rotation error (deg) | opacity RMSE | log-scale RMSE | base colour RMSE | SH 1-3 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| lossless_lzma | 0 | 0.00 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| lossless_deflate | 0 | 0.00 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| f16_all | 0.00018 | 0.01 | 0.0000 | 0.0016 | 0.0002 | 0.0000 |
| q8_pos16 | 0.00059 | 0.38 | 0.0011 | 0.0235 | 0.0133 | 0.0017 |
| q8_pos16_posclip | 2.8e-05 | 0.38 | 0.0011 | 0.0235 | 0.0133 | 0.0017 |
| q8_pos16_clip | 2.8e-05 | 0.38 | 0.0011 | 0.0235 | 0.0254 | 0.0037 |
| q8_pos16_posclip_sh2 | 2.8e-05 | 0.38 | 0.0011 | 0.0235 | 0.0133 | 0.0629 |
| q8_pos16_posclip_sh1 | 2.8e-05 | 0.38 | 0.0011 | 0.0235 | 0.0133 | 0.0796 |
| q8_pos16_posclip_sh0 | 2.8e-05 | 0.38 | 0.0011 | 0.0235 | 0.0133 | 0.0863 |
| q8_pos16_clip_shN6 | 2.8e-05 | 0.38 | 0.0011 | 0.0235 | 0.0254 | 0.0049 |
| q8_pos16_clip_shN4 | 2.8e-05 | 0.38 | 0.0011 | 0.0235 | 0.0254 | 0.0144 |

## Reconstruction error, bicycle (sanity check, not image quality)

| Setting | position RMSE | rotation error (deg) | opacity RMSE | log-scale RMSE | base colour RMSE | SH 1-3 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| lossless_lzma | 0 | 0.00 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| lossless_deflate | 0 | 0.00 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| f16_all | 0.00038 | 0.02 | 0.0000 | 0.0017 | 0.0002 | 0.0000 |
| q8_pos16 | 0.0028 | 0.38 | 0.0011 | 0.0253 | 0.0153 | 0.0017 |
| q8_pos16_posclip | 0.00011 | 0.38 | 0.0011 | 0.0253 | 0.0153 | 0.0017 |
| q8_pos16_clip | 0.00011 | 0.38 | 0.0011 | 0.0253 | 0.0302 | 0.0038 |
| q8_pos16_posclip_sh2 | 0.00011 | 0.38 | 0.0011 | 0.0253 | 0.0153 | 0.0622 |
| q8_pos16_posclip_sh1 | 0.00011 | 0.38 | 0.0011 | 0.0253 | 0.0153 | 0.0803 |
| q8_pos16_posclip_sh0 | 0.00011 | 0.38 | 0.0011 | 0.0253 | 0.0153 | 0.0896 |
| q8_pos16_clip_shN6 | 0.00011 | 0.38 | 0.0011 | 0.0253 | 0.0302 | 0.0050 |
| q8_pos16_clip_shN4 | 0.00011 | 0.38 | 0.0011 | 0.0253 | 0.0302 | 0.0148 |
