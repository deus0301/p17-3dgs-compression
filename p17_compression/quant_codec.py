"""QuantCodec: per-attribute quantisation + SH degree reduction, written to one file.

Each attribute is stored in one of three ways, chosen by its entry in params["bits"]:
    32      float32, exact (lossless)
    "f16"   float16
    1..16   uniform quantisation to that many bits, bit-packed

Before uniform quantisation, two attributes are moved to a better-behaved form:
    quats      normalised to length 1 and flipped so w >= 0 (q and -q are the
               same rotation), so every component lies in [-1, 1]
    opacities  converted from logit to opacity in [0, 1] (sigmoid), so the
               levels are spread over what is actually visible; decoded back
               to logit
float32 and float16 store the gsplat values unchanged, so all-32 is lossless.

Other parameters:
    sh_degree       keep SH degrees 0..sh_degree and drop the rest (3 = keep all)
    clip_pct        {attribute: p}: fit the quantisation range to the p-th and
                    (100-p)-th percentiles instead of min/max, so a few
                    outliers do not waste levels
    keep_outliers   [attribute, ...]: rows that fall outside the clipped range
                    are stored exactly (float32 + row index) instead of being
                    clamped. Meant for positions, where about 0.5 % of
                    Gaussians lie far from the scene.
    compression     "lzma" (default), "deflate" or "none"
"""

import copy

import numpy as np

from p17_compression import bitpack, container
from p17_compression.base import Codec, GaussianSet, KEYS, check_gaussians, sh_degree_of
from p17_compression.quantise import dequantise, fit_range, quantise

DEFAULT_PARAMS = {
    "bits": {"means": 16, "scales": 8, "quats": 8, "opacities": 8, "sh0": 8, "shN": 8},
    "sh_degree": 3,
    "clip_pct": {},
    "keep_outliers": [],
    "compression": "lzma",
}

LOSSLESS_PARAMS = {
    "bits": {k: 32 for k in KEYS},
    "sh_degree": 3,
    "clip_pct": {},
    "keep_outliers": [],
    "compression": "lzma",
}

_EPS = 1e-6


def full_params(params: dict) -> dict:
    """DEFAULT_PARAMS overlaid with the given params (bits merged per attribute)."""
    out = copy.deepcopy(DEFAULT_PARAMS)
    for key, value in params.items():
        if key == "bits":
            out["bits"].update(value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _to_storage_form(key, x):
    """Transform applied before uniform quantisation (see module docstring)."""
    if key == "quats":
        q = x / np.linalg.norm(x, axis=1, keepdims=True)
        return np.where(q[:, :1] < 0, -q, q)
    if key == "opacities":
        return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))
    return x


def _from_storage_form(key, x):
    if key == "opacities":
        a = np.clip(x.astype(np.float64), _EPS, 1 - _EPS)
        return np.log(a / (1 - a)).astype(np.float32)
    return x


class QuantCodec(Codec):
    name = "quant"

    def encode(self, g: GaussianSet, out_path: str, params: dict) -> str:
        p = full_params(params)
        n = check_gaussians(g)
        degree = int(p["sh_degree"])
        if not 0 <= degree <= sh_degree_of(g):
            raise ValueError(f"sh_degree {degree} not in 0..{sh_degree_of(g)}")
        k = (degree + 1) ** 2 - 1

        attrs = dict(g)
        attrs["shN"] = g["shN"][:, :k, :]
        header = {"codec": self.name, "params": p, "n": n, "sh_degree": degree, "attrs": {}}
        blobs = {}

        for key in KEYS:
            x = attrs[key].reshape(n, -1)        # one row per Gaussian
            bits = p["bits"][key]
            meta = {"shape": list(attrs[key].shape)}

            if bits == 32:
                meta["kind"] = "f32"
                blobs[key] = x.astype("<f4").tobytes()
            elif bits == "f16":
                meta["kind"] = "f16"
                blobs[key] = x.astype("<f2").tobytes()
            elif isinstance(bits, int) and 1 <= bits <= 16:
                if x.shape[1] == 0:              # e.g. shN at SH degree 0
                    meta["kind"] = "empty"
                    header["attrs"][key] = meta
                    continue
                y = _to_storage_form(key, x)
                lo, hi = fit_range(y, p["clip_pct"].get(key, 0.0))
                codes = quantise(y, bits, lo, hi)
                meta.update(kind="uniform", bits=bits, lo=lo.tolist(), hi=hi.tolist())
                blobs[key] = bitpack.pack(codes, bits)

                if key in p["keep_outliers"]:
                    outside = np.any((y < lo) | (y > hi), axis=1)
                    idx = np.flatnonzero(outside).astype("<u4")
                    meta["n_outliers"] = int(idx.size)
                    blobs[key + ".outlier_idx"] = idx.tobytes()
                    blobs[key + ".outlier_values"] = x[idx].astype("<f4").tobytes()
            else:
                raise ValueError(f"bits for {key} must be 32, 'f16' or 1..16, got {bits!r}")
            header["attrs"][key] = meta

        container.save(out_path, header, blobs, compression=p["compression"])
        return out_path

    def decode(self, path: str) -> GaussianSet:
        header, blobs = container.load(path)
        if header.get("codec") != self.name:
            raise ValueError(f"{path} was written by codec {header.get('codec')!r}, not {self.name!r}")
        n = header["n"]
        g = {}
        for key in KEYS:
            meta = header["attrs"][key]
            shape = tuple(meta["shape"])
            row = int(np.prod(shape[1:]))
            kind = meta["kind"]

            if kind == "f32":
                x = np.frombuffer(blobs[key], dtype="<f4").reshape(n, row)
            elif kind == "f16":
                x = np.frombuffer(blobs[key], dtype="<f2").astype(np.float32).reshape(n, row)
            elif kind == "empty":
                x = np.zeros((n, 0), dtype=np.float32)
            elif kind == "uniform":
                lo = np.asarray(meta["lo"], dtype=np.float32)
                hi = np.asarray(meta["hi"], dtype=np.float32)
                codes = bitpack.unpack(blobs[key], meta["bits"], n * row).reshape(n, row)
                x = _from_storage_form(key, dequantise(codes, meta["bits"], lo, hi))
                if "n_outliers" in meta:
                    idx = np.frombuffer(blobs[key + ".outlier_idx"], dtype="<u4")
                    values = np.frombuffer(blobs[key + ".outlier_values"], dtype="<f4").reshape(-1, row)
                    x = x.copy()
                    x[idx] = values
            else:
                raise ValueError(f"unknown storage kind {kind!r} for {key}")
            g[key] = np.ascontiguousarray(x, dtype=np.float32).reshape(shape)
        check_gaussians(g)
        return g
