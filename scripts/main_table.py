"""Print the report's main table from a run, and compare the run with the reported results.

    python scripts/main_table.py --results RUN_DIR/results

Speed is only shown if the run includes the FPS benchmark. Differences are shown,
never hidden or corrected: GPU training and fine-tuning aren't exactly repeatable."""

import argparse
import csv
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODEC = "q8_pos16_clip_shN4"
MODELS = [("Original", "baseline_ply", "original"), ("Quantised only", CODEC + ".p17", "unpruned_shN4"),
          ("80% + 4-bit shN", f"keep80_ft_{CODEC}", "keep80_ft_shN4"),
          ("60% + 4-bit shN", f"keep60_ft_{CODEC}", "keep60_ft_shN4")]


def load(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {(r["scene"], r["name"]): r for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=os.path.join(REPO, "results"))
    p.add_argument("--reference", default=os.path.join(REPO, "results"))
    a = p.parse_args()
    run, fps = load(a.results, "eval.csv"), load(a.results, "fps_final.csv")
    ref = load(a.reference, "eval.csv")

    lines = ["| Scene | Model | MB | Compression | PSNR drop (dB) | SSIM | LPIPS-VGG | FPS | Speed |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scene in ("garden", "bicycle"):
        for label, name, fps_name in MODELS:
            r, q = run[scene, name], fps.get((scene, fps_name))
            speed = f"{q['fps_median']} | {q['speedup']}x" if q else "not run | not run"
            lines.append(f"| {scene} | {label} | {r['size_mb']} | {r['compression']}x | {r['psnr_drop']} | "
                         f"{r['ssim']} | {r['lpips_vgg']} | {speed} |")
    table = "\n".join(lines)
    print("\nMAIN TABLE\n" + table)
    if os.path.abspath(a.results) == os.path.abspath(a.reference):
        return

    with open(os.path.join(a.results, "main_table.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(table + "\n")
    print("\nTHIS RUN MINUS THE REPORTED RESULTS")
    worst = {}
    for key in sorted(set(run) & set(ref)):
        diff = {m: float(run[key][m]) - float(ref[key][m]) for m in ("psnr", "ssim", "lpips_vgg", "size_mb")}
        print(f"{key[0]:8s} {key[1]:36s} " + "  ".join(f"{m} {d:+.4f}" for m, d in diff.items()))
        for m, d in diff.items():
            worst[m] = max(worst.get(m, 0), abs(d))
    print("largest differences:", {m: round(d, 4) for m, d in worst.items()})
    missing = sorted(set(ref) - set(run))
    print("reported rows missing from this run:", missing or "none")


if __name__ == "__main__":
    main()
