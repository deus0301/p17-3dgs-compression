"""Turn the CSVs from scripts/encode_configs.py into a markdown table.

Usage:
    python -m analysis.summarise_sizes --in OUTPUTS/step2 --out results/step2/size_check.md
"""

import argparse
import csv
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(os.path.join(args.in_dir, "sizes.csv"), encoding="utf-8") as f:
        sizes = list(csv.DictReader(f))
    with open(os.path.join(args.in_dir, "attribute_errors.csv"), encoding="utf-8") as f:
        errors = list(csv.DictReader(f))

    scenes = list(dict.fromkeys(r["scene"] for r in sizes))
    configs = list(dict.fromkeys(r["config"] for r in sizes))
    size = {(r["scene"], r["config"]): r for r in sizes}
    err = {(r["scene"], r["config"], r["attribute"]): r["error"] for r in errors}

    lines = ["# File sizes per setting (measured on disk)", "",
             "Ratio is against the 236 MB float32 baseline. Quality (PSNR) is not "
             "measured here: that needs rendering on the GPU.", ""]
    header = "| Setting | " + " | ".join(f"{s} MB | {s} ratio" for s in scenes) + " |"
    lines += [header, "|---|" + "---:|---:|" * len(scenes)]
    for c in configs:
        cells = []
        for s in scenes:
            r = size[(s, c)]
            cells += [f"{float(r['size_mb']):.1f}", f"{float(r['ratio']):.2f}x"]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")

    metrics = [("means", "position RMSE", "{:.2g}"), ("quats", "rotation error (deg)", "{:.2f}"),
               ("opacities", "opacity RMSE", "{:.4f}"), ("scales", "log-scale RMSE", "{:.4f}"),
               ("sh0", "base colour RMSE", "{:.4f}"), ("shN", "SH 1-3 RMSE", "{:.4f}")]
    for s in scenes:
        lines += ["", f"## Reconstruction error, {s} (sanity check, not image quality)", "",
                  "| Setting | " + " | ".join(m[1] for m in metrics) + " |",
                  "|---|" + "---:|" * len(metrics)]
        for c in configs:
            cells = [fmt.format(float(err[(s, c, key)])) for key, _, fmt in metrics]
            lines.append(f"| {c} | " + " | ".join(cells) + " |")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
