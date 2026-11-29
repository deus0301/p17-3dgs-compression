"""Encode checkpoints with a list of codec settings and record real file sizes.

Usage (from the repo root):
    python -m scripts.encode_configs \
        --ckpt garden=PATH/garden/ckpt_29999_rank0.pt \
        --ckpt bicycle=PATH/bicycle/ckpt_29999_rank0.pt \
        --configs configs/step2_size_check.json \
        --out outputs/step2

For each scene x config this writes:
    <out>/<scene>/<config>.p17     the compressed file (hand these to the eval script)
and two tables:
    <out>/sizes.csv                one row per file: size, ratio, bits per Gaussian, timings
    <out>/attribute_errors.csv     per attribute: compressed bytes and reconstruction error

Sizes are measured from the file on disk. Reconstruction errors (position RMSE,
rotation angle, opacity RMSE, ...) are a sanity check only: they are NOT image quality. PSNR / SSIM
/ LPIPS come from Apoorv's evaluation on the GPU.
"""

import argparse
import csv
import json
import os
import time

import numpy as np

from p17_compression import container
from p17_compression.base import KEYS
from p17_compression.io import load_checkpoint
from p17_compression.quant_codec import QuantCodec, full_params

BYTES_PER_FLOAT = 4


def rmse(a, b):
    if a.size == 0:            # e.g. shN when SH degree 0 is kept
        return 0.0
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def attribute_error(key, decoded, original):
    """Error in units that mean something for each attribute.
    Returns (metric name, value)."""
    if key == "quats":
        # Angle between the two rotations, in degrees (q and -q are the same rotation).
        # Computed from the chord length, which stays accurate for tiny angles.
        a = original.astype(np.float64)
        b = decoded.astype(np.float64)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        chord = np.minimum(np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1))
        angle = 4 * np.arcsin(np.clip(chord / 2, 0, 1))
        return "mean rotation error (deg)", float(np.degrees(angle).mean())
    if key == "opacities":
        sig = lambda x: 1 / (1 + np.exp(-x.astype(np.float64)))
        return "RMSE of opacity (0-1)", rmse(sig(decoded), sig(original))
    if key == "scales":
        return "RMSE of log-scale", rmse(decoded, original)
    if key == "means":
        return "RMSE of position (scene units)", rmse(decoded, original)
    if key == "shN":
        # Over all original coefficients; degrees that were dropped count as 0.
        padded = np.zeros_like(original)
        padded[:, :decoded.shape[1], :] = decoded
        return "RMSE of SH coefficient (dropped = 0)", rmse(padded, original)
    return "RMSE of SH coefficient", rmse(decoded, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", action="append", required=True, help="scene=path/to/ckpt.pt (repeatable)")
    parser.add_argument("--configs", required=True, help="JSON file: {name: params, ...}")
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", nargs="*", help="run only these config names")
    parser.add_argument("--errors-only", action="store_true",
                        help="do not encode; recompute attribute_errors.csv from existing files")
    args = parser.parse_args()

    with open(args.configs, encoding="utf-8") as f:
        configs = json.load(f)
    if args.only:
        configs = {k: v for k, v in configs.items() if k in args.only}

    os.makedirs(args.out, exist_ok=True)
    size_rows, attr_rows = [], []
    codec = QuantCodec()

    for item in args.ckpt:
        scene, ckpt_path = item.split("=", 1)
        g = load_checkpoint(ckpt_path)
        n = g["means"].shape[0]
        baseline_bytes = n * sum(g[k][0].size for k in KEYS) * BYTES_PER_FLOAT
        os.makedirs(os.path.join(args.out, scene), exist_ok=True)

        for name, params in configs.items():
            path = os.path.join(args.out, scene, f"{name}.p17")
            t0 = time.perf_counter()
            if not args.errors_only:
                codec.encode(g, path, params)
            t1 = time.perf_counter()
            back = codec.decode(path)
            t2 = time.perf_counter()

            size = os.path.getsize(path)
            row = {
                "scene": scene, "config": name, "codec": codec.name,
                "n_gaussians": n, "file_bytes": size, "size_mb": round(size / 1e6, 3),
                "ratio": round(baseline_bytes / size, 2),
                "bits_per_gaussian": round(8 * size / n, 1),
                "encode_s": round(t1 - t0, 1), "decode_s": round(t2 - t1, 1),
                "params": json.dumps(full_params(params), sort_keys=True),
            }
            size_rows.append(row)
            print(f"{scene:8s} {name:28s} {row['size_mb']:9.2f} MB  {row['ratio']:6.2f}x  "
                  f"enc {row['encode_s']}s dec {row['decode_s']}s")

            blob_bytes = container.blob_sizes(path)
            for key in KEYS:
                stored = sum(v for k, v in blob_bytes.items() if k == key or k.startswith(key + "."))
                metric, value = attribute_error(key, back[key], g[key])
                attr_rows.append({
                    "scene": scene, "config": name, "attribute": key,
                    "compressed_bytes": stored, "error_metric": metric, "error": value,
                })
            attr_rows.append({"scene": scene, "config": name, "attribute": "header+zip overhead",
                              "compressed_bytes": size - sum(blob_bytes[k] for k in blob_bytes
                                                             if k != "header.json"),
                              "error_metric": "", "error": ""})

    outputs = [("attribute_errors.csv", attr_rows)]
    if not args.errors_only:
        outputs.insert(0, ("sizes.csv", size_rows))
    for filename, rows in outputs:
        with open(os.path.join(args.out, filename), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("wrote " + ", ".join(os.path.join(args.out, name) for name, _ in outputs))


if __name__ == "__main__":
    main()
