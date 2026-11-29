"""Pruning only: keep the top-k Gaussians by importance, measure test PSNR.
No fine-tuning, no quantisation. est_size_mb = 236 bytes per Gaussian
(uncompressed float32), calculated rather than measured on disk."""
import argparse, csv, os, sys
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--scenes", nargs="+", default=["garden", "bicycle"])
p.add_argument("--keep", nargs="+", type=float, default=[1.0, 0.8, 0.6, 0.4, 0.2])
p.add_argument("--outputs", default="~/p17/outputs")
p.add_argument("--scores", default="/mnt/d/p17_share")
p.add_argument("--examples", default="~/p17/src/gsplat/examples")
p.add_argument("--baseline", default="results/baseline.csv")
p.add_argument("--out", default="results/prune_only.csv")
a = p.parse_args()

from seeding import set_seed

set_seed()
examples = os.path.expanduser(a.examples)
sys.path.insert(0, examples)
from datasets.colmap import Parser, Dataset
from gsplat import rasterization

dev = "cuda"
with open(a.baseline) as f:
    baseline = {r["scene"]: float(r["psnr"]) for r in csv.DictReader(f)}
rows = []

for scene in a.scenes:
    ckpt = os.path.join(os.path.expanduser(a.outputs), scene, "ckpts", "ckpt_29999_rank0.pt")
    s = torch.load(ckpt, map_location=dev, weights_only=True)["splats"]
    s = {k: v.detach() for k, v in s.items()}
    score = np.load(os.path.join(a.scores, scene, "importance.npy"))
    N = s["means"].shape[0]
    assert score.shape == (N,), "scores and checkpoint do not match"
    order = torch.from_numpy(np.argsort(-score, kind="stable").copy()).to(dev)

    parser = Parser(data_dir=os.path.join(examples, "data/360_v2", scene),
                    factor=4, normalize=True, test_every=8)
    ds = Dataset(parser, split="val")
    views = []
    for i in range(len(ds)):
        d = ds[i]
        views.append((torch.linalg.inv(d["camtoworld"].float())[None],
                      d["K"].float()[None], d["image"].float() / 255.0))

    full_psnr = None
    for keep in sorted(set(a.keep) | {1.0}, reverse=True):
        idx = order[:int(round(N * keep))]
        means, quats = s["means"][idx], s["quats"][idx]
        scales, opac = torch.exp(s["scales"][idx]), torch.sigmoid(s["opacities"][idx])
        colors = torch.cat([s["sh0"][idx], s["shN"][idx]], 1)
        sh_degree = int(colors.shape[1] ** 0.5) - 1
        psnrs = []
        with torch.no_grad():
            for viewmat, K, gt in views:
                h, w = gt.shape[:2]
                img = rasterization(means, quats, scales, opac, colors, viewmat.to(dev),
                                    K.to(dev), w, h, sh_degree=sh_degree)[0][0]
                mse = ((img.clamp(0, 1) - gt.to(dev)) ** 2).mean()
                psnrs.append((-10 * torch.log10(mse)).item())
        psnr = sum(psnrs) / len(psnrs)
        if full_psnr is None:
            full_psnr = psnr
            print(f"{scene}: 100% PSNR {psnr:.3f}, baseline.csv {baseline[scene]:.3f}, "
                  f"difference {psnr - baseline[scene]:+.3f}")
        row = dict(scene=scene, keep=keep, num_gaussians=len(idx),
                   est_size_mb=round(len(idx) * 236 / 1e6, 1),
                   psnr=round(psnr, 3), psnr_drop=round(full_psnr - psnr, 3))
        rows.append(row)
        print(row)

with open(a.out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("wrote", a.out)
