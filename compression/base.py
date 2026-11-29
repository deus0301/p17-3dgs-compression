"""P17 compression interface (proposal v0.2, to be confirmed with Apoorv).

How the harness uses it, in order:

    g = load_gaussians(ckpt_path)                      # harness: gsplat .pt -> dict below
    g, keep = pruner.prune(g, importance, params)      # Kritika, runs on CPU
    importance = importance[keep]                      # keep scores in sync
    g = fine_tune(g, steps=..., densify=False)         # harness, GPU, optional
    path = codec.encode(g, out_path, params)           # Kritika: writes ONE file
    size_mb = os.path.getsize(path) / 1e6              # harness: real on-disk size
    g_hat = codec.decode(path)                         # Kritika: file -> dict below
    metrics = evaluate(g_hat, sh_degree=sh_degree_of(g_hat))   # harness

Rules
- Evaluation always uses codec.decode(path), never an in-memory copy, so
  size and quality come from the same file.
- Everything needed to decode (codebooks, ranges, bit widths, params) is
  inside that one file, so its size is the full cost.
- MB = 10**6 bytes, matching the 236 MB baseline (1M Gaussians x 59 float32).
- decode() may return Gaussians in a different order than encode() received.
  Rendering does not depend on order.
- The SH degree can drop during compression. The harness must render with
  sh_degree_of(g_hat), not a hard-coded 3.
"""

import numpy as np

# A Gaussian set is a plain dict of float32 numpy arrays (CPU), using gsplat's
# names and conventions (see docs/baseline_notes.md):
#   "means"     (N, 3)     positions, gsplat normalised world space
#   "scales"    (N, 3)     log-space
#   "quats"     (N, 4)     w, x, y, z; may be unnormalised
#   "opacities" (N,)       logit-space
#   "sh0"       (N, 1, 3)  base colour (SH degree 0)
#   "shN"       (N, K, 3)  higher-order SH, K = (degree + 1)**2 - 1; K = 0 for degree 0
# Harness conversion: {k: torch.from_numpy(v).cuda() for k, v in g.items()}
GaussianSet = dict[str, np.ndarray]

KEYS = ("means", "scales", "quats", "opacities", "sh0", "shN")


def sh_degree_of(g: GaussianSet) -> int:
    """SH degree implied by the shape of shN (K = 0, 3, 8, 15 -> degree 0..3)."""
    k = g["shN"].shape[1]
    degree = round((k + 1) ** 0.5) - 1
    if (degree + 1) ** 2 - 1 != k:
        raise ValueError(f"shN has {k} coefficients, which is not a valid SH size")
    return degree


def check_gaussians(g: GaussianSet) -> int:
    """Check keys, shapes and dtypes. Returns N. Raises ValueError on a mismatch."""
    missing = [k for k in KEYS if k not in g]
    if missing:
        raise ValueError(f"missing keys: {missing}")
    n = g["means"].shape[0]
    expected = {
        "means": (n, 3),
        "scales": (n, 3),
        "quats": (n, 4),
        "opacities": (n,),
        "sh0": (n, 1, 3),
    }
    for key, shape in expected.items():
        if g[key].shape != shape:
            raise ValueError(f"{key} has shape {g[key].shape}, expected {shape}")
    if g["shN"].ndim != 3 or g["shN"].shape[0] != n or g["shN"].shape[2] != 3:
        raise ValueError(f"shN has shape {g['shN'].shape}, expected ({n}, K, 3)")
    sh_degree_of(g)
    for key in KEYS:
        if g[key].dtype != np.float32:
            raise ValueError(f"{key} is {g[key].dtype}, expected float32")
    return n


class Pruner:
    """Removes Gaussians. Runs before the optional fine-tune."""

    name = "base"

    def prune(self, g: GaussianSet, importance: np.ndarray,
              params: dict) -> tuple[GaussianSet, np.ndarray]:
        """Return (pruned set, keep), where keep holds the indices of the kept
        Gaussians in the input, sorted ascending.
        importance: (N,) array, row i = Gaussian i, higher = more important.
        params: JSON-serialisable dict, e.g. {"keep_ratio": 0.8}."""
        raise NotImplementedError


class Codec:
    """Encodes a Gaussian set to one file and decodes it back. Runs after the fine-tune."""

    name = "base"

    def encode(self, g: GaussianSet, out_path: str, params: dict) -> str:
        """Write the compressed file and return its path.
        params: JSON-serialisable dict, e.g. {"sh_degree": 2, "bits": {...}},
        and also stored in the file so it describes itself."""
        raise NotImplementedError

    def decode(self, path: str) -> GaussianSet:
        """Read a file written by encode() and return a full float32 Gaussian set."""
        raise NotImplementedError
