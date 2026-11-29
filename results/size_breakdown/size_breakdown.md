# Size breakdown of the baseline checkpoints

Both scenes: 1,000,000 Gaussians, SH degree 3, 59 float32 values per Gaussian = 236 bytes -> 236.0 MB of Gaussian data.

| Attribute | Values / Gaussian | Bytes / Gaussian | MB (float32) | Share of file |
|---|---:|---:|---:|---:|
| Position (x, y, z) | 3 | 12 | 12.0 | 5.1% |
| Scale (size on 3 axes, log) | 3 | 12 | 12.0 | 5.1% |
| Rotation (quaternion) | 4 | 16 | 16.0 | 6.8% |
| Opacity (logit) | 1 | 4 | 4.0 | 1.7% |
| Base colour (SH degree 0) | 3 | 12 | 12.0 | 5.1% |
| View-dependent colour (SH degrees 1-3) | 45 | 180 | 180.0 | 76.3% |
|   of which SH degree 1 | 9 | 36 | 36.0 | 15.3% |
|   of which SH degree 2 | 15 | 60 | 60.0 | 25.4% |
|   of which SH degree 3 | 21 | 84 | 84.0 | 35.6% |

## garden

**Colour energy by SH degree** (share of sum of squared SH coefficients)

| SH degree | Share of colour energy | Share of file |
|---|---:|---:|
| 0 | 90.75% | 5.1% |
| 1 | 1.37% | 15.3% |
| 2 | 2.95% | 25.4% |
| 3 | 4.92% | 35.6% |

**Positions**

- Distance from median centre: median 0.966, 99th pct 3.97, max 160
- Full range per axis: 139, 182, 48
- Central 0.1-99.9 % range per axis: 8.15, 7.17, 1.74
- 16-bit step over full range: 0.00211, 0.00277, 0.000732
- 16-bit step over central range: 0.000124, 0.000109, 2.65e-05
- Gaussians outside the central box: 0.44%
- Gaussian size, largest axis: median 0.00485; smallest axis: median 4.03e-05
- Largest 16-bit step vs median Gaussian size (largest axis): full range 0.57x, central range 0.026x

**Opacity** (after sigmoid)

- Median 0.18
- Share below threshold: <0.005: 0.15%, <0.01: 0.26%, <0.05: 7.34%, <0.1: 24.28%

**Rotation**

- Quaternion length: median 1.23, range 0.345 to 4.63 (not normalised)

**Colour value ranges**

- sh0: -2.47 to 10.4 (0.1-99.9 %: -1.88 to 3.86)
- shN: -1.22 to 1.17 (0.1-99.9 %: -0.372 to 0.379)

## bicycle

**Colour energy by SH degree** (share of sum of squared SH coefficients)

| SH degree | Share of colour energy | Share of file |
|---|---:|---:|
| 0 | 91.91% | 5.1% |
| 1 | 1.60% | 15.3% |
| 2 | 2.59% | 25.4% |
| 3 | 3.90% | 35.6% |

**Positions**

- Distance from median centre: median 0.72, 99th pct 11.2, max 485
- Full range per axis: 637, 729, 496
- Central 0.1-99.9 % range per axis: 34.4, 24.2, 4.36
- 16-bit step over full range: 0.00972, 0.0111, 0.00758
- 16-bit step over central range: 0.000524, 0.000369, 6.66e-05
- Gaussians outside the central box: 0.56%
- Gaussian size, largest axis: median 0.00495; smallest axis: median 5.02e-05
- Largest 16-bit step vs median Gaussian size (largest axis): full range 2.25x, central range 0.106x

**Opacity** (after sigmoid)

- Median 0.133
- Share below threshold: <0.005: 1.49%, <0.01: 2.25%, <0.05: 17.76%, <0.1: 38.83%

**Rotation**

- Quaternion length: median 1.26, range 0.367 to 3.53 (not normalised)

**Colour value ranges**

- sh0: -2.78 to 12.3 (0.1-99.9 %: -2.07 to 4.91)
- shN: -0.984 to 1.03 (0.1-99.9 %: -0.374 to 0.377)
