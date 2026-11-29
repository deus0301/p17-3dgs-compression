"""Per-Gaussian importance: blending weight (transmittance * alpha) summed
over all pixels of all TRAINING views. Test views are never used.
Output: float32 .npy of shape [N], same row order as the .pt checkpoint.
Higher = more important."""
import argparse, os, sys
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--data-dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--data-factor", type=int, default=4)
p.add_argument("--test-every", type=int, default=8)
p.add_argument("--examples", default="~/p17/src/gsplat/examples")
a = p.parse_args()

from seeding import set_seed

set_seed()
sys.path.insert(0, os.path.expanduser(a.examples))
from datasets.colmap import Parser, Dataset
from gsplat import rasterization

dev = "cuda"
s = torch.load(a.ckpt, map_location=dev, weights_only=True)["splats"]
means, quats = s["means"].detach(), s["quats"].detach()
scales = torch.exp(s["scales"]).detach()
opacities = torch.sigmoid(s["opacities"]).detach()
N = means.shape[0]

parser = Parser(data_dir=a.data_dir, factor=a.data_factor, normalize=True, test_every=a.test_every)
ds = Dataset(parser, split="train")
score = torch.zeros(N, dtype=torch.float64, device=dev)
alpha_total = 0.0

for i in range(len(ds)):
    d = ds[i]
    h, w = d["image"].shape[:2]
    viewmat = torch.linalg.inv(d["camtoworld"].to(dev).float())[None]
    K = d["K"].to(dev).float()[None]
    ones = torch.ones(N, 3, device=dev, requires_grad=True)
    img, alpha, _ = rasterization(means, quats, scales, opacities, ones,
                                  viewmat, K, w, h, sh_degree=None)
    img[..., 0].sum().backward()
    score += ones.grad[:, 0].double()
    alpha_total += alpha.detach().double().sum().item()
    if (i + 1) % 20 == 0 or i + 1 == len(ds):
        print(f"{i + 1}/{len(ds)} views")

out = score.float().cpu().numpy()
assert out.shape == (N,) and np.isfinite(out).all()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.save(a.out, out)

# Blending weights must add up to the total rendered alpha.
print("check (should be close to 1.0):", round(score.sum().item() / alpha_total, 4))
print("shape:", out.shape, "| never visible:", int((out <= 0).sum()))
ranked = np.sort(out.astype(np.float64))[::-1]
for k in (0.8, 0.6, 0.4, 0.2):
    print(f"top {k:.0%} of Gaussians hold {ranked[:int(N * k)].sum() / ranked.sum():.2%} of total weight")
