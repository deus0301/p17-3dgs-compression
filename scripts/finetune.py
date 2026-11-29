"""Prune by importance, then fine-tune on TRAINING views only.
The Gaussian count is fixed: no densification, relocation, noise or opacity reset.
Loss is the trainer's 0.8 * L1 + 0.2 * (1 - SSIM), without its opacity/scale
regularisers. Test views are only used for PSNR before and after.
keep = 1.0 is a control: it shows what the extra steps do without pruning.
est_size_mb = 236 bytes per Gaussian (uncompressed), calculated."""
import argparse, csv, os, sys
import numpy as np
import torch
import tqdm

p = argparse.ArgumentParser()
p.add_argument("--scenes", nargs="+", default=["garden", "bicycle"])
p.add_argument("--keep", nargs="+", type=float, default=[1.0, 0.8, 0.6, 0.4])
p.add_argument("--steps", type=int, default=5000)
p.add_argument("--lr-scale", type=float, default=0.2, help="x trainer LRs (all except means)")
p.add_argument("--means-lr-scale", type=float, default=0.1, help="x trainer's initial means LR")
p.add_argument("--outputs", default="~/p17/outputs")
p.add_argument("--save-dir", default="~/p17/outputs/finetune")
p.add_argument("--scores", default="/mnt/d/p17_share")
p.add_argument("--examples", default="~/p17/src/gsplat/examples")
p.add_argument("--out", default="results/finetune.csv")
a = p.parse_args()

from seeding import set_seed

set_seed()
examples = os.path.expanduser(a.examples)
sys.path.insert(0, examples)
from datasets.colmap import Parser, Dataset
from gsplat import export_splats, rasterization
from gsplat.losses import l1_loss, ssim_loss

dev = "cuda"
BASE_LR = {"scales": 5e-3, "opacities": 5e-2, "quats": 1e-3, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
MEANS_LR = 1.6e-4


def render(s, view):
    viewmat, K, img = view
    h, w = img.shape[:2]
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    return rasterization(s["means"], s["quats"], torch.exp(s["scales"]),
                         torch.sigmoid(s["opacities"]), colors, viewmat.to(dev), K.to(dev),
                         w, h, sh_degree=int(colors.shape[1] ** 0.5) - 1)[0]


def target(view):
    return view[2].to(dev).float()[None] / 255.0


@torch.no_grad()
def test_psnr(s, views):
    out = []
    for v in views:
        mse = ((render(s, v).clamp(0, 1) - target(v)) ** 2).mean()
        out.append((-10 * torch.log10(mse)).item())
    return sum(out) / len(out)


def load_views(parser, split):
    ds = Dataset(parser, split=split)
    ds.preload_images()  # uint8 in RAM
    return [(torch.linalg.inv(d["camtoworld"])[None], d["K"][None], d["image"])
            for d in (ds[i] for i in range(len(ds)))]


def save_row(row):
    """Add the row to the CSV, replacing an earlier run with the same settings."""
    key = lambda r: tuple(float(r[k]) if k != "scene" else r[k]
                          for k in ("scene", "keep", "steps", "lr_scale", "means_lr_scale"))
    rows = []
    if os.path.exists(a.out):
        with open(a.out) as f:
            rows = [r for r in csv.DictReader(f) if key(r) != key(row)]
    rows.append(row)
    with open(a.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)


os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
for scene in a.scenes:
    ckpt = os.path.join(os.path.expanduser(a.outputs), scene, "ckpts", "ckpt_29999_rank0.pt")
    full = {k: v.detach() for k, v in
            torch.load(ckpt, map_location="cpu", weights_only=True)["splats"].items()}
    score = np.load(os.path.join(a.scores, scene, "importance.npy"))
    N = full["means"].shape[0]
    assert score.shape == (N,), "scores and checkpoint do not match"
    order = np.argsort(-score, kind="stable")

    parser = Parser(data_dir=os.path.join(examples, "data/360_v2", scene),
                    factor=4, normalize=True, test_every=8)
    train, test = load_views(parser, "train"), load_views(parser, "val")
    scene_scale = float(parser.scene_scale) * 1.1  # same as simple_trainer.py
    baseline = test_psnr({k: v.to(dev) for k, v in full.items()}, test)
    print(f"{scene}: {len(train)} train / {len(test)} test views, unpruned PSNR {baseline:.3f}")

    for keep in a.keep:
        set_seed()  # same seed for every model, so each run stands alone
        # Sorted, so the kept Gaussians stay in their original order.
        idx = np.sort(order[:int(round(N * keep))])
        idx_t = torch.from_numpy(idx)
        s = {k: torch.nn.Parameter(v[idx_t].to(dev)) for k, v in full.items()}
        before = test_psnr(s, test)

        lrs = {k: lr * a.lr_scale for k, lr in BASE_LR.items()}
        lrs["means"] = MEANS_LR * scene_scale * a.means_lr_scale
        opt = torch.optim.Adam([{"params": [s[k]], "lr": lr} for k, lr in lrs.items()],
                               eps=1e-15, fused=True)
        # All learning rates decay to 10% of their starting value.
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1.0 / a.steps))

        queue = []
        bar = tqdm.tqdm(range(a.steps), desc=f"{scene} keep {keep:.0%}")
        for step in bar:
            if not queue:
                queue = torch.randperm(len(train)).tolist()
            view = train[queue.pop()]
            img, gt = render(s, view), target(view)
            l1 = l1_loss(img, gt).mean()
            ssim = ssim_loss(img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))
            loss = torch.lerp(l1, ssim, 0.2)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            if step % 100 == 0:
                bar.set_postfix(loss=f"{loss.item():.4f}")

        after = test_psnr(s, test)
        final = {k: v.detach() for k, v in s.items()}
        assert all(torch.isfinite(v).all() for v in final.values()), "NaN/Inf after fine-tuning"
        out_dir = os.path.join(os.path.expanduser(a.save_dir), scene, f"keep{round(keep * 100)}")
        os.makedirs(out_dir, exist_ok=True)
        torch.save({"step": a.steps, "splats": {k: v.cpu() for k, v in final.items()}},
                   os.path.join(out_dir, "ckpt.pt"))
        export_splats(**final, format="ply", save_to=os.path.join(out_dir, "point_cloud.ply"))
        np.save(os.path.join(out_dir, "kept_indices.npy"), idx)  # rows in the original .pt

        row = dict(scene=scene, keep=keep, steps=a.steps, lr_scale=a.lr_scale,
                   means_lr_scale=a.means_lr_scale, num_gaussians=len(idx),
                   est_size_mb=round(len(idx) * 236 / 1e6, 1),
                   psnr_unpruned=round(baseline, 3), psnr_before=round(before, 3),
                   psnr_after=round(after, 3), psnr_drop=round(baseline - after, 3))
        save_row(row)
        print(row)
        del s, opt, sched, final
        torch.cuda.empty_cache()
print("wrote", a.out)
