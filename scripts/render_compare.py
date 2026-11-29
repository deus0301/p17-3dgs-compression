"""Side-by-side renders: ground truth, original, 80% + 4-bit shN, 60% + 4-bit shN.

    python -m scripts.render_compare          (from the repo root, needs the GPU)

Nothing is picked by hand, and the choice is deliberately unfavourable:
    view   the test view where the 60% model loses the most PSNR vs the original
    crop   the window in that view where the 60% model's squared error grows the
           most over the original's
So these are worst cases, not typical ones. Compressed models are decoded from
their .p17 files. Writes results/final/visual_<scene>.png and visual_views.csv
(PSNR of every model on every test view)."""

import argparse
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODEC = "q8_pos16_clip_shN4"
MODELS = [("Original", "{scene}/ply/point_cloud_29999.ply"),
          ("80% + 4-bit shN", f"step3/keep80/{{scene}}/{CODEC}.p17"),
          ("60% + 4-bit shN", f"step3/keep60/{{scene}}/{CODEC}.p17")]
CROP_W, CROP_H = 260, 168


@torch.no_grad()
def render_all(path, views):
    """Render every view. Returns images on the CPU, clamped to [0, 1]."""
    from evaluate import check_splats, load_builtin
    from gsplat import rasterization
    from p17_compression.codec import decode

    raw = decode(path) if path.endswith(".p17") else load_builtin(path)
    s = {k: v.cuda() for k, v in check_splats(raw).items()}
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    out = []
    for viewmat, K, img in views:
        h, w = img.shape[:2]
        out.append(rasterization(s["means"], s["quats"], torch.exp(s["scales"]),
                                 torch.sigmoid(s["opacities"]), colors, viewmat.cuda(), K.cuda(),
                                 w, h, sh_degree=math.isqrt(colors.shape[1]) - 1)[0][0]
                   .clamp(0, 1).cpu())
    return out


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean())).item()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default="~/p17/outputs")
    p.add_argument("--examples", default="~/p17/src/gsplat/examples")
    p.add_argument("--results", default=os.path.join(REPO, "results", "final"))
    a = p.parse_args()
    examples = os.path.expanduser(a.examples)
    sys.path[:0] = [examples, REPO]
    from datasets.colmap import Dataset, Parser

    os.makedirs(a.results, exist_ok=True)
    names = [name for name, _ in MODELS]
    rows = []
    for scene in ("garden", "bicycle"):
        parser = Parser(data_dir=os.path.join(examples, "data", "360_v2", scene),
                        factor=4, normalize=True, test_every=8)
        ds = Dataset(parser, split="val")
        views, gts, files = [], [], []
        for i in range(len(ds)):
            d = ds[i]
            views.append((torch.linalg.inv(d["camtoworld"])[None], d["K"][None], d["image"]))
            gts.append(d["image"].float() / 255.0)
            files.append(parser.image_names[ds.indices[i]])

        images = {}
        for name, rel in MODELS:
            path = os.path.join(os.path.expanduser(a.outputs), rel.format(scene=scene))
            images[name] = render_all(path, views)
            torch.cuda.empty_cache()
        scores = {n: [psnr(img, gt) for img, gt in zip(images[n], gts)] for n in names}
        for i, f in enumerate(files):
            rows.append(dict(scene=scene, view=i, image=f,
                             **{n: f"{scores[n][i]:.3f}" for n in names}))
        print(scene, {n: round(sum(v) / len(v), 3) for n, v in scores.items()})

        # Worst view for the 60% model, then the worst window inside it.
        drops = [o - s for o, s in zip(scores[names[0]], scores[names[-1]])]
        v = max(range(len(drops)), key=drops.__getitem__)
        gt = gts[v]
        extra = (((images[names[-1]][v] - gt) ** 2).mean(-1)
                 - ((images[names[0]][v] - gt) ** 2).mean(-1))
        windows = F.avg_pool2d(extra[None, None], (CROP_H, CROP_W), stride=8)[0, 0]
        row, col = divmod(int(windows.argmax()), windows.shape[1])
        y, x = row * 8, col * 8
        print(f"{scene}: view {v} ({files[v]}), PSNR drop at 60% {drops[v]:.3f} dB "
              f"(mean {sum(drops) / len(drops):.3f}), crop x={x} y={y}")

        panels = [("Ground truth", gt)] + [(n, images[n][v]) for n in names]
        h, w = gt.shape[:2]
        fig, axes = plt.subplots(2, 4, figsize=(15, 5.3), layout="constrained",
                                 gridspec_kw={"height_ratios": [1, 1]})
        for c, (title, img) in enumerate(panels):
            label = title if c == 0 else f"{title}\n{scores[title][v]:.2f} dB on this view"
            axes[0, c].imshow(img.numpy())
            axes[0, c].set_title(label, fontsize=11)
            axes[0, c].add_patch(plt.Rectangle((x, y), CROP_W, CROP_H, fill=False,
                                               ec="#eb6834", lw=2))
            axes[1, c].imshow(img[y:y + CROP_H, x:x + CROP_W].numpy(), interpolation="nearest")
            for ax in axes[:, c]:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[:].set_visible(False)
        fig.suptitle(f"{scene.capitalize()}: the test view and crop where the 60% model "
                     f"does worst ({files[v]})", fontsize=12)
        fig.savefig(os.path.join(a.results, f"visual_{scene}.png"), dpi=130)
        plt.close(fig)

    with open(os.path.join(a.results, "visual_views.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", a.results)


if __name__ == "__main__":
    main()
