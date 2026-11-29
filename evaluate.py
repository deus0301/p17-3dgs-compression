"""Evaluate models loaded from disk: PSNR, SSIM, LPIPS, size, Gaussian count, FPS.

  python evaluate.py --scene garden --input model.ply --name baseline_ply
  python evaluate.py --scene garden --input folder/ --batch --decoder p17_compression.codec:decode

--input    one model (a file, or a folder if the model is several files)
--batch    treat every item directly inside --input as a separate model
--decoder  "module:function", importable from the repo root. Called as
           function(path), it must return a dict of tensors in gsplat's format:
             means [N,3], quats [N,4] wxyz, scales [N,3] log,
             opacities [N] logit, sh0 [N,1,3], shN [N,K,3]
           Without it, .ply and gsplat .pt files are supported.

Size is the bytes on disk of the file, or of every file in the folder, so
everything the decoder needs (codebooks, metadata) must be stored there.
Metrics match gsplat's simple_trainer.py: test views (every 8th image), averaged
per image. LPIPS-Alex uses normalize=True. LPIPS-VGG uses normalize=False, which
the trainer says is equivalent to the official 3DGS code.
FPS: render only, 3 warm-up renders, then every test view x --repeats,
CUDA-synchronised. Decoding time is reported separately (decode_s).
psnr_drop and compression are relative to results/baseline.csv."""
import argparse, csv, importlib, math, os, sys, time, traceback
import torch

from scripts.seeding import set_seed

REPO = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["scene", "name", "psnr", "psnr_drop", "ssim", "lpips_alex", "lpips_vgg",
          "num_gaussians", "size_bytes", "size_mb", "compression", "fps",
          "ms_per_frame", "decode_s", "resolution", "test_views"]


def load_builtin(path):
    if path.endswith(".ply"):
        from gsplat.exporter import load_ply_to_splats
        return load_ply_to_splats(path)
    if path.endswith(".pt"):
        return torch.load(path, map_location="cpu", weights_only=True)["splats"]
    raise ValueError(f"no built-in loader for {path}; pass --decoder module:function")


def get_decoder(spec):
    if spec is None:
        return load_builtin
    module, _, func = spec.partition(":")
    if not func:
        raise SystemExit("--decoder must look like module:function")
    return getattr(importlib.import_module(module), func)


def disk_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(root, f))
               for root, _, files in os.walk(path) for f in files)


def check_splats(s):
    """Catch format mistakes here, instead of as a confusing render error."""
    keys = ["means", "quats", "scales", "opacities", "sh0", "shN"]
    missing = [k for k in keys if k not in s]
    if missing:
        raise ValueError(f"decoder output is missing {missing}")
    n, k = s["means"].shape[0], s["shN"].shape[1]
    want = {"means": (n, 3), "quats": (n, 4), "scales": (n, 3),
            "opacities": (n,), "sh0": (n, 1, 3), "shN": (n, k, 3)}
    for key, shape in want.items():
        if tuple(s[key].shape) != shape:
            raise ValueError(f"{key} has shape {tuple(s[key].shape)}, expected {shape}")
        if not torch.isfinite(s[key]).all():
            raise ValueError(f"{key} contains NaN or Inf")
    if math.isqrt(k + 1) ** 2 != k + 1:
        raise ValueError(f"shN has {k} coefficients, which is not a full SH degree")
    return {key: s[key].detach().float() for key in keys}


def save_row(path, row):
    """Add the row to the CSV, replacing an earlier row with the same scene and name."""
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if (r["scene"], r["name"]) != (row["scene"], row["name"])]
    rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(path, decode, views, metrics, repeats, dev="cuda"):
    from gsplat import rasterization
    t0 = time.perf_counter()
    raw = decode(path)
    torch.cuda.synchronize()  # in case the decoder uses the GPU
    decode_s = time.perf_counter() - t0
    s = {k: v.to(dev) for k, v in check_splats(raw).items()}
    del raw

    scales, opacities = torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh_degree = math.isqrt(colors.shape[1]) - 1
    cams = [(v.to(dev), K.to(dev), img.shape[1], img.shape[0]) for v, K, img in views]

    def render(v, K, w, h):
        return rasterization(s["means"], s["quats"], scales, opacities, colors,
                             v, K, w, h, sh_degree=sh_degree)[0]

    # FPS first, before the metric networks use the GPU for this model.
    for c in cams[:3]:
        render(*c)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        for c in cams:
            render(*c)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / (repeats * len(cams))

    values = {name: [] for name in metrics}
    for cam, (_, _, img) in zip(cams, views):
        pred = render(*cam).clamp(0, 1).permute(0, 3, 1, 2)
        gt = (img.to(dev).float()[None] / 255.0).permute(0, 3, 1, 2)
        for name, metric in metrics.items():
            values[name].append(metric(pred, gt).item())
            metric.reset()
    out = {name: sum(v) / len(v) for name, v in values.items()}
    out.update(num_gaussians=s["means"].shape[0], decode_s=decode_s,
               fps=1 / dt, ms_per_frame=dt * 1000)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--batch", action="store_true")
    p.add_argument("--name", help="row name in the CSV (default: file or folder name)")
    p.add_argument("--decoder")
    p.add_argument("--lpips", nargs="*", choices=["alex", "vgg"], default=["alex", "vgg"])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--data-dir", help="default: <examples>/data/360_v2/<scene>")
    p.add_argument("--examples", default="~/p17/src/gsplat/examples")
    p.add_argument("--baseline", default=os.path.join(REPO, "results", "baseline.csv"))
    p.add_argument("--out", default=os.path.join(REPO, "results", "eval.csv"))
    a = p.parse_args()
    set_seed()

    examples = os.path.expanduser(a.examples)
    sys.path[:0] = [examples, REPO]
    decode = get_decoder(a.decoder)

    src = os.path.abspath(os.path.expanduser(a.input))
    if not os.path.exists(src):
        raise SystemExit(f"not found: {src}")
    if a.batch:
        if a.name or not os.path.isdir(src):
            raise SystemExit("--batch needs a folder and cannot be used with --name")
        paths = [os.path.join(src, f) for f in sorted(os.listdir(src)) if not f.startswith(".")]
        if not paths:
            raise SystemExit(f"nothing to evaluate in {src}")
    else:
        paths = [src]

    with open(a.baseline, newline="") as f:
        base = next((r for r in csv.DictReader(f) if r["scene"] == a.scene), None)
    if base is None:
        raise SystemExit(f"{a.scene} is not in {a.baseline}")

    from datasets.colmap import Dataset, Parser
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as LPIPS

    data_dir = a.data_dir or os.path.join(examples, "data", "360_v2", a.scene)
    parser = Parser(data_dir=data_dir, factor=4, normalize=True, test_every=8)
    ds = Dataset(parser, split="val")
    ds.preload_images()
    views = [(torch.linalg.inv(d["camtoworld"])[None], d["K"][None], d["image"])
             for d in (ds[i] for i in range(len(ds)))]

    metrics = {"psnr": PeakSignalNoiseRatio(data_range=1.0),
               "ssim": StructuralSimilarityIndexMeasure(data_range=1.0)}
    if "alex" in a.lpips:
        metrics["lpips_alex"] = LPIPS(net_type="alex", normalize=True)
    if "vgg" in a.lpips:
        metrics["lpips_vgg"] = LPIPS(net_type="vgg", normalize=False)
    metrics = {k: m.to("cuda") for k, m in metrics.items()}

    failed = []
    for path in paths:
        name = a.name or os.path.basename(path)
        try:
            size = disk_size(path)
            r = evaluate(path, decode, views, metrics, a.repeats)
        except Exception:  # one bad file must not stop the rest of the batch
            traceback.print_exc()
            failed.append(name)
            continue
        finally:
            torch.cuda.empty_cache()
        h, w = views[0][2].shape[:2]
        row = dict(scene=a.scene, name=name,
                   psnr=f"{r['psnr']:.3f}",
                   psnr_drop=f"{float(base['psnr']) - r['psnr']:.3f}",
                   ssim=f"{r['ssim']:.4f}",
                   lpips_alex=f"{r['lpips_alex']:.4f}" if "lpips_alex" in r else "",
                   lpips_vgg=f"{r['lpips_vgg']:.4f}" if "lpips_vgg" in r else "",
                   num_gaussians=r["num_gaussians"], size_bytes=size,
                   size_mb=f"{size / 1e6:.2f}",
                   compression=f"{int(base['size_bytes']) / size:.2f}",
                   fps=f"{r['fps']:.1f}", ms_per_frame=f"{r['ms_per_frame']:.2f}",
                   decode_s=f"{r['decode_s']:.2f}",
                   resolution=f"{w}x{h}", test_views=len(views))
        save_row(a.out, row)
        print(row)

    print(f"{len(paths) - len(failed)} evaluated, {len(failed)} failed")
    if failed:
        raise SystemExit("FAILED: " + ", ".join(failed))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
