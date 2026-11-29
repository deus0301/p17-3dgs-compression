# Compression (Kritika's part)

Pruning + quantisation for 3DGS checkpoints, written against the interface in
`p17_compression/base.py`. Everything here runs on CPU.

Status: the size analysis, file format, quantisation codec and tests are done.
Pruning and fine-tuning run on the GPU in `scripts/finetune.py`, so the `Pruner`
interface in `base.py` isn't implemented. Codebooks haven't been tried. Final
results: `results/final/summary.md`.

## Layout

| Path | What it is |
|---|---|
| `p17_compression/base.py` | Interface: GaussianSet dict, `Pruner`, `Codec`, `sh_degree_of` |
| `p17_compression/io.py` | `load_checkpoint()`: gsplat `.pt` -> GaussianSet (works with or without torch) |
| `p17_compression/quantise.py` | Uniform quantisation primitives |
| `p17_compression/bitpack.py` | Packs k-bit codes so k bits really cost k bits on disk |
| `p17_compression/container.py` | The `.p17` file: one zip with a JSON header + compressed blobs |
| `p17_compression/quant_codec.py` | `QuantCodec`: per-attribute bits, SH degree, range clipping, position outliers |
| `p17_compression/codec.py` | `decode()` adapter used by `evaluate.py --decoder p17_compression.codec:decode` |
| `analysis/size_breakdown.py` | Step 1: bytes per attribute, value statistics, figures |
| `scripts/encode_configs.py` | Encode checkpoints with a list of settings, record real file sizes |
| `configs/step2_size_check.json` | The first list of settings |
| `tests/test_roundtrip.py` | Round-trip tests (synthetic + optional real checkpoints) |
| `docs/representation_notes.md` | Plain-language notes on what a Gaussian stores |

## Setup (Windows PowerShell, CPU only)

```powershell
cd $env:USERPROFILE\p17-3dgs-compression
py -3.14 -m venv .venv                      # once
.\.venv\Scripts\Activate.ps1
pip install -r env\requirements-cpu.txt     # Apoorv's pinned versions
pip install pytest matplotlib               # if not already in the requirements
```

Checkpoints live outside the repo:

```
%USERPROFILE%\p17\outputs\garden\ckpt_29999_rank0.pt
%USERPROFILE%\p17\outputs\bicycle\ckpt_29999_rank0.pt
```

## Reproduce

All commands from the repo root with the venv active.

**Tests** (about a second; the real-checkpoint tests take a few minutes each):

```powershell
python -m pytest tests -q
$env:P17_CKPT_GARDEN  = "$env:USERPROFILE\p17\outputs\garden\ckpt_29999_rank0.pt"
$env:P17_CKPT_BICYCLE = "$env:USERPROFILE\p17\outputs\bicycle\ckpt_29999_rank0.pt"
python -m pytest tests -q -k real          # lossless round trip on both scenes
```

**Step 1: size breakdown** (seconds):

```powershell
python -m analysis.size_breakdown `
  --ckpt garden="$env:USERPROFILE\p17\outputs\garden\ckpt_29999_rank0.pt" `
  --ckpt bicycle="$env:USERPROFILE\p17\outputs\bicycle\ckpt_29999_rank0.pt" `
  --out results\size_breakdown
```

**Step 2: encode with each setting and measure file sizes** (about 15 minutes
for both scenes, mostly the two lossless LZMA encodes):

```powershell
python -m scripts.encode_configs `
  --ckpt garden="$env:USERPROFILE\p17\outputs\garden\ckpt_29999_rank0.pt" `
  --ckpt bicycle="$env:USERPROFILE\p17\outputs\bicycle\ckpt_29999_rank0.pt" `
  --configs configs\step2_size_check.json `
  --out "$env:USERPROFILE\p17\outputs\step2"
```

This writes one `.p17` file per scene and setting (for Apoorv's evaluation), plus
`sizes.csv` and `attribute_errors.csv`. Add `--only NAME [NAME ...]` to run a
subset.

## Using a codec from the harness

```python
import os
from p17_compression.io import load_checkpoint
from p17_compression.quant_codec import QuantCodec
from p17_compression.base import sh_degree_of

g = load_checkpoint("garden/ckpt_29999_rank0.pt")
codec = QuantCodec()
path = codec.encode(g, "garden_q8.p17", {"clip_pct": {"means": 0.1}, "keep_outliers": ["means"]})
size_mb = os.path.getsize(path) / 1e6
g_hat = codec.decode(path)                  # evaluate THIS, rendered at sh_degree_of(g_hat)
```

Parameters are documented at the top of `p17_compression/quant_codec.py`.
