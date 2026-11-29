"""Write baseline.csv from the trainer's own final scores and the size of the .ply file.

    python scripts/make_baseline_csv.py --outputs RUN_DIR --out RUN_DIR/results/baseline.csv"""

import argparse
import csv
import json
import os

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--outputs", required=True, help="folder holding <scene>/stats and <scene>/ply")
p.add_argument("--out", required=True)
p.add_argument("--scenes", nargs="+", default=["garden", "bicycle"])
a = p.parse_args()

rows = []
for scene in a.scenes:
    root = os.path.join(os.path.expanduser(a.outputs), scene)
    with open(os.path.join(root, "stats", "val_step29999.json")) as f:
        stats = json.load(f)
    size = os.path.getsize(os.path.join(root, "ply", "point_cloud_29999.ply"))
    rows.append(dict(scene=scene, psnr=f"{stats['psnr']:.3f}", ssim=f"{stats['ssim']:.4f}",
                     lpips_alex=f"{stats['lpips']:.4f}", num_gaussians=stats["num_GS"],
                     size_bytes=size, size_mb=f"{size / 1e6:.2f}"))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("wrote", a.out)
