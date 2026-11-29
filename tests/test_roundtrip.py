"""Round-trip tests for the file format and quantisation.

Fast tests use small synthetic Gaussian sets. Tests on the real checkpoints run
only when the paths are given, e.g. in PowerShell:
    $env:P17_CKPT_GARDEN = "C:\\Users\\LENOVO\\p17\\outputs\\garden\\ckpt_29999_rank0.pt"
    $env:P17_CKPT_BICYCLE = "C:\\Users\\LENOVO\\p17\\outputs\\bicycle\\ckpt_29999_rank0.pt"
    python -m pytest tests -v
"""

import os
import shutil

import numpy as np
import pytest

from p17_compression import bitpack, container
from p17_compression.base import check_gaussians, sh_degree_of
from p17_compression.quant_codec import LOSSLESS_PARAMS, QuantCodec, full_params
from p17_compression.quantise import dequantise, fit_range, quantise, step_size


def synthetic_gaussians(n=1003, seed=0):
    """Random Gaussians with the same layout and rough value ranges as gsplat.
    n is deliberately not a multiple of 8, to exercise bit-packing edges."""
    rng = np.random.default_rng(seed)
    means = rng.normal(0, 1, (n, 3))
    means[:5] *= 200                                   # a few far-away outliers
    return {
        "means": means.astype(np.float32),
        "scales": rng.normal(-7, 2, (n, 3)).astype(np.float32),
        "quats": rng.normal(0, 1, (n, 4)).astype(np.float32),
        "opacities": rng.normal(-1.5, 3, n).astype(np.float32),
        "sh0": rng.normal(0.3, 1, (n, 1, 3)).astype(np.float32),
        "shN": rng.normal(0, 0.1, (n, 15, 3)).astype(np.float32),
    }


# --- bit-packing -----------------------------------------------------------

@pytest.mark.parametrize("bits", list(range(1, 17)) + [24, 32])
@pytest.mark.parametrize("count", [0, 1, 7, 8, 1001])
def test_bitpack_exact(bits, count):
    rng = np.random.default_rng(bits * 1000 + count)
    values = rng.integers(0, 1 << bits, count, dtype=np.uint64)
    data = bitpack.pack(values, bits)
    assert len(data) == bitpack.packed_size(count, bits) == (count * bits + 7) // 8
    assert np.array_equal(bitpack.unpack(data, bits, count), values)


def test_bitpack_across_chunks():
    count = bitpack.CHUNK + 13
    values = np.random.default_rng(1).integers(0, 1 << 5, count)
    data = bitpack.pack(values, 5)
    assert len(data) == bitpack.packed_size(count, 5)
    assert np.array_equal(bitpack.unpack(data, 5, count), values)


def test_bitpack_rejects_overflow():
    with pytest.raises(ValueError):
        bitpack.pack(np.array([8]), 3)


# --- quantisation ----------------------------------------------------------

@pytest.mark.parametrize("bits", [1, 4, 8, 12, 16])
def test_quantise_error_within_half_step(bits):
    x = np.random.default_rng(bits).normal(0, 1, (5000, 3)).astype(np.float32)
    lo, hi = fit_range(x)
    y = dequantise(quantise(x, bits, lo, hi), bits, lo, hi)
    err = np.abs(y.astype(np.float64) - x)
    # half a step, plus float32 rounding of the decoded value
    assert np.all(err <= step_size(bits, lo, hi) / 2 + 1e-6 * (1 + np.abs(x)))


def test_quantise_clips_outside_range():
    x = np.array([[-10.0], [0.0], [10.0]], dtype=np.float32)
    lo, hi = np.array([-1.0], np.float32), np.array([1.0], np.float32)
    y = dequantise(quantise(x, 8, lo, hi), 8, lo, hi)
    assert y[0, 0] == pytest.approx(-1.0) and y[2, 0] == pytest.approx(1.0)


def test_constant_channel_does_not_divide_by_zero():
    x = np.full((10, 2), 3.5, dtype=np.float32)
    lo, hi = fit_range(x)
    y = dequantise(quantise(x, 8, lo, hi), 8, lo, hi)
    assert np.allclose(y, 3.5)


# --- container -------------------------------------------------------------

@pytest.mark.parametrize("method", ["lzma", "deflate", "none"])
def test_container_roundtrip(tmp_path, method):
    blobs = {"a": b"hello" * 100, "b": bytes(range(256))}
    path = str(tmp_path / "x.p17")
    container.save(path, {"note": "test"}, blobs, compression=method)
    header, back = container.load(path)
    assert header["note"] == "test" and back == blobs


# --- codec -----------------------------------------------------------------

def test_lossless_roundtrip_is_exact(tmp_path):
    g = synthetic_gaussians()
    path = QuantCodec().encode(g, str(tmp_path / "lossless.p17"), LOSSLESS_PARAMS)
    back = QuantCodec().decode(path)
    for key in g:
        assert back[key].dtype == np.float32
        assert np.array_equal(back[key], g[key]), key


def test_decode_needs_only_the_file(tmp_path):
    """Everything required to decode is inside the file (moved elsewhere, still decodes)."""
    g = synthetic_gaussians()
    path = QuantCodec().encode(g, str(tmp_path / "a.p17"), {"clip_pct": {"means": 1.0},
                                                            "keep_outliers": ["means"]})
    moved = tmp_path / "other" / "b.p17"
    moved.parent.mkdir()
    shutil.move(path, moved)
    back = QuantCodec().decode(str(moved))
    check_gaussians(back)


@pytest.mark.parametrize("bits", [16, 12, 8, 6])
def test_quantised_error_bounds(tmp_path, bits):
    g = synthetic_gaussians()
    params = {"bits": {"means": bits, "scales": bits, "sh0": bits, "shN": bits,
                       "quats": bits, "opacities": bits}}
    back = QuantCodec().decode(QuantCodec().encode(g, str(tmp_path / "q.p17"), params))

    for key in ("means", "scales", "sh0", "shN"):
        x = g[key].reshape(len(g["means"]), -1)
        lo, hi = fit_range(x)
        bound = step_size(bits, lo, hi) / 2 + 1e-5 * (1 + np.abs(x))
        assert np.all(np.abs(back[key].reshape(x.shape) - x) <= bound), key

    # Opacity is quantised after sigmoid, so compare in that space.
    a, b = (1 / (1 + np.exp(-o.astype(np.float64))) for o in (g["opacities"], back["opacities"]))
    lo, hi = fit_range(a[:, None])
    assert np.all(np.abs(a - b) <= step_size(bits, lo, hi)[0] / 2 + 1e-5)

    # Rotations: same rotation up to sign, compared on normalised quaternions.
    q = g["quats"] / np.linalg.norm(g["quats"], axis=1, keepdims=True)
    dot = np.abs(np.sum(q * back["quats"], axis=1))
    assert np.all(dot > 1 - 4 * (2.0 / ((1 << bits) - 1)))


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_sh_degree_reduction(tmp_path, degree):
    g = synthetic_gaussians()
    back = QuantCodec().decode(QuantCodec().encode(
        g, str(tmp_path / "d.p17"), {"sh_degree": degree, "bits": {"shN": 32}}))
    k = (degree + 1) ** 2 - 1
    assert back["shN"].shape == (len(g["means"]), k, 3)
    assert sh_degree_of(back) == degree
    assert np.array_equal(back["shN"], g["shN"][:, :k, :])


def test_position_outliers_kept_exactly(tmp_path):
    g = synthetic_gaussians()
    params = {"clip_pct": {"means": 1.0}, "keep_outliers": ["means"]}
    back = QuantCodec().decode(QuantCodec().encode(g, str(tmp_path / "o.p17"), params))
    lo, hi = fit_range(g["means"], 1.0)
    outside = np.any((g["means"] < lo) | (g["means"] > hi), axis=1)
    assert outside[:5].all()                                   # the planted far-away points
    assert np.array_equal(back["means"][outside], g["means"][outside])
    inside_err = np.abs(back["means"][~outside] - g["means"][~outside])
    assert np.all(inside_err <= step_size(16, lo, hi) / 2 + 1e-5)


def test_smaller_bits_give_smaller_files(tmp_path):
    g = synthetic_gaussians(n=20000)
    sizes = []
    for bits in (16, 8, 4):
        path = QuantCodec().encode(g, str(tmp_path / f"{bits}.p17"),
                                   {"bits": {k: bits for k in g}, "compression": "none"})
        sizes.append(os.path.getsize(path))
    assert sizes[0] > sizes[1] > sizes[2]


def test_bad_params_rejected(tmp_path):
    g = synthetic_gaussians()
    with pytest.raises(ValueError):
        QuantCodec().encode(g, str(tmp_path / "x.p17"), {"bits": {"means": 20}})
    with pytest.raises(ValueError):
        QuantCodec().encode(g, str(tmp_path / "x.p17"), {"sh_degree": 4})


def test_full_params_merges_bits():
    p = full_params({"bits": {"shN": 4}})
    assert p["bits"]["shN"] == 4 and p["bits"]["means"] == 16


# --- real checkpoints (optional) -------------------------------------------

REAL = {s: os.environ.get(f"P17_CKPT_{s.upper()}") for s in ("garden", "bicycle")}


@pytest.mark.parametrize("scene", [s for s, p in REAL.items() if p])
def test_real_checkpoint_lossless(tmp_path, scene):
    from p17_compression.io import load_checkpoint
    g = load_checkpoint(REAL[scene])
    path = QuantCodec().encode(g, str(tmp_path / f"{scene}.p17"), LOSSLESS_PARAMS)
    back = QuantCodec().decode(path)
    for key in g:
        assert np.array_equal(back[key], g[key]), key
