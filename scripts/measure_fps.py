"""Render-only FPS for a gsplat checkpoint over the test views.
Method: 3 warm-up renders, then every test view rendered --repeats times,
torch.cuda.synchronize() before and after timing. No metrics, no image saving."""
import argparse, json, os, sys, time
import torch

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--data-dir", required=True)
p.add_argument("--data-factor", type=int, default=4)
p.add_argument("--test-every", type=int, default=8)
p.add_argument("--repeats", type=int, default=10)
p.add_argument("--examples", default="~/p17/src/gsplat/examples")
a = p.parse_args()

sys.path.insert(0, os.path.expanduser(a.examples))
from datasets.colmap import Parser, Dataset
from gsplat import rasterization

dev = "cuda"
s = torch.load(a.ckpt, map_location=dev, weights_only=True)["splats"]
means, quats = s["means"], s["quats"]
scales = torch.exp(s["scales"])
opacities = torch.sigmoid(s["opacities"])
colors = torch.cat([s["sh0"], s["shN"]], 1)
sh_degree = int(colors.shape[1] ** 0.5) - 1

parser = Parser(data_dir=a.data_dir, factor=a.data_factor, normalize=True, test_every=a.test_every)
ds = Dataset(parser, split="val")
cams = []
for i in range(len(ds)):
    d = ds[i]
    h, w = d["image"].shape[:2]
    viewmat = torch.linalg.inv(d["camtoworld"].to(dev).float())[None]
    cams.append((viewmat, d["K"].to(dev).float()[None], w, h))

def render(v, K, w, h):
    return rasterization(means, quats, scales, opacities, colors, v, K, w, h, sh_degree=sh_degree)[0]

with torch.no_grad():
    for c in cams[:3]:
        render(*c)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(a.repeats):
        for c in cams:
            render(*c)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / (a.repeats * len(cams))

print(json.dumps({"num_gaussians": means.shape[0], "views": len(cams),
                  "resolution": f"{cams[0][2]}x{cams[0][3]}",
                  "ms_per_frame": round(dt * 1000, 2), "fps": round(1 / dt, 1)}))
