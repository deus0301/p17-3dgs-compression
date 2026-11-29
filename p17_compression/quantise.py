"""Uniform quantisation: map floats in [lo, hi] onto 2**bits evenly spaced levels.

Each value becomes an integer code. Decoding maps the code back to the level it
stands for, so the error for a value inside [lo, hi] is at most half a step,
where step = (hi - lo) / (2**bits - 1). Values outside [lo, hi] are clipped.

Ranges are per channel: lo and hi have the shape of one row (x.shape[1:]), so
for example each of the 45 SH coefficients gets its own range.
"""

import numpy as np


def fit_range(x: np.ndarray, clip_pct: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel range over axis 0. clip_pct > 0 ignores that percentage
    of values at each end (so outliers do not stretch the range)."""
    x = x.astype(np.float64)
    if clip_pct > 0:
        lo, hi = np.percentile(x, [clip_pct, 100 - clip_pct], axis=0)
    else:
        lo, hi = x.min(axis=0), x.max(axis=0)
    lo, hi = np.atleast_1d(lo).astype(np.float32), np.atleast_1d(hi).astype(np.float32)
    hi = np.where(hi > lo, hi, np.nextafter(lo, np.float32(np.inf)))   # avoid a zero-width range
    return lo, hi


def quantise(x: np.ndarray, bits: int, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Return integer codes in 0 .. 2**bits - 1 (uint32), same shape as x."""
    levels = (1 << bits) - 1
    lo64, hi64 = lo.astype(np.float64), hi.astype(np.float64)
    t = (np.clip(x, lo64, hi64) - lo64) / (hi64 - lo64)
    return np.rint(t * levels).astype(np.uint32)


def dequantise(codes: np.ndarray, bits: int, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Map codes back to float32 values."""
    levels = (1 << bits) - 1
    lo64, hi64 = lo.astype(np.float64), hi.astype(np.float64)
    return (lo64 + codes.astype(np.float64) / levels * (hi64 - lo64)).astype(np.float32)


def step_size(bits: int, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Distance between neighbouring levels, per channel."""
    return (hi.astype(np.float64) - lo.astype(np.float64)) / ((1 << bits) - 1)
