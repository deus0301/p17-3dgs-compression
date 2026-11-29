# What a 3D Gaussian Splatting scene stores, and where the bytes go

Notes for presenting step 1. Every number here was measured on our own baseline
checkpoints (gsplat, MCMC, 1M-Gaussian cap, SH degree 3, 30k iterations) by
`analysis/size_breakdown.py`. Full tables: `results/size_breakdown/size_breakdown.md`.

## The idea in one paragraph

A 3DGS scene is a cloud of about a million small, soft, coloured blobs called
Gaussians. Each blob has a position, a size and orientation (so it can be
stretched into a flat disc or a thin needle), a transparency, and a colour that
can change slightly depending on where you look from. To draw an image, the
renderer projects every blob onto the screen and blends them front to back.
There is no mesh and no texture: the file is just a long list of blobs.

## What each Gaussian stores

| Attribute | Numbers | What it means | How gsplat stores it |
|---|---:|---|---|
| Position | 3 | where the blob's centre is (x, y, z) | plain coordinates |
| Scale | 3 | how big the blob is along its 3 axes | log of the size, so tiny and large sizes both fit |
| Rotation | 4 | which way the blob is turned | a quaternion (4 numbers for a 3D rotation); ours are not normalised to length 1 |
| Opacity | 1 | how see-through it is | "logit" form: any number, turned into 0..1 by a sigmoid |
| Base colour | 3 | its colour seen from anywhere (R, G, B) | SH degree 0 |
| View-dependent colour | 45 | how the colour shifts with viewing angle (shine, reflections) | SH degrees 1, 2, 3 |

**Spherical harmonics (SH), simply:** a way to describe a colour that changes
with direction, using a few numbers. Degree 0 is one flat colour. Each extra
degree adds finer detail in how the colour changes with angle. Degree d needs
2d + 1 numbers per colour channel, so degrees 1, 2 and 3 need 3 + 5 + 7 = 15
numbers per channel, times 3 channels = 45 numbers.

Total: 59 numbers per Gaussian, each a 4-byte float, so **236 bytes per
Gaussian** and **236 MB for 1M Gaussians**. This matches the baseline file size.

## Where the bytes go

| Part | Share of the file |
|---|---:|
| View-dependent colour (SH 1-3) | **76.3%** |
| of which SH degree 3 alone | 35.6% |
| Rotation | 6.8% |
| Position | 5.1% |
| Scale | 5.1% |
| Base colour | 5.1% |
| Opacity | 1.7% |

Figure: `results/size_breakdown/fig_size_breakdown.png`.

**Takeaway:** three-quarters of the file describes how colour changes with
viewing angle. Shrinking that part is the biggest lever. Making positions or
rotations smaller can never save more than a few percent each.

## What the values look like (and what that means for compression)

1. **Most colour energy is in the base colour.** The base colour holds about
   91-92% of the colour energy (sum of squared SH coefficients) in both
   scenes. Degree 3 holds 3.9% (bicycle) to 4.9% (garden) of the energy but
   costs 36% of the file. This
   suggests the higher degrees can be stored much more coarsely, or dropped.
   Caveat: energy share is not the same as visual importance. Shine and
   reflections are small in energy but can be noticeable, so this has to be
   confirmed by rendering and measuring PSNR.
   Figure: `fig_sh_energy.png`.

2. **Almost no Gaussians are nearly invisible.** Only 0.15% (garden) and 1.5%
   (bicycle) have opacity below 0.005. The MCMC training strategy recycles
   faint blobs, so simple "delete the transparent ones" pruning removes very
   little. Pruning has to use importance (contribution to the images) instead.
   Figure: `fig_opacity.png`.

3. **Positions have a long tail.** Half the Gaussians are within about 1 unit
   of the scene centre, but a few (about 0.5%) sit tens to hundreds of units
   away (distant background). If positions are quantised to 16 bits over the
   full range, the step between levels is 0.57x (garden) and 2.25x (bicycle)
   the size of a typical Gaussian, which would visibly shift them. Over the
   central range (ignoring the 0.1% most extreme on each side) the step is
   only 0.03x and 0.11x. So we quantise the central box and store the few
   far-away Gaussians exactly. Measured cost: 56 KB (garden) and 72 KB
   (bicycle) after compression.
   Figure: `fig_position_spread.png`.

4. **Rotations are not normalised.** Quaternion lengths range from about 0.35
   to 4.6. Only the direction matters for rotation, so we normalise before
   quantising and all four numbers then lie in [-1, 1].

5. **Colour values are mostly small, with rare outliers.** 99.8% of the
   view-dependent coefficients lie within about +/-0.38, but the extremes
   reach +/-1.2. Fitting the quantisation range to the central 99.8% gives
   about 3x finer steps for nearly every value.

## How this shapes the method

- Spend most effort on the view-dependent colour: lower SH degree, fewer
  bits, codebooks.
- Positions: 16 bits over the central box, plus exact storage for outliers.
- Rotation, scale, opacity, base colour: 8 bits is the starting point, to be
  tuned by the sweep.
- Pruning: importance-based, mild, mainly for FPS. Apoorv's prune-only test
  shows quality drops quickly without fine-tuning.
