"""Back-to-back FPS comparison of the original and compressed models.

    python scripts/fps_benchmark.py

Every model is measured once per round by evaluate.py (a fresh process: 3
warm-up renders, then every test view x 10, CUDA-synchronised). .p17 files are
decoded from disk first; decoding time is not part of FPS.

One extra run per scene is done first and thrown away, so that the first model
is not measured on a cold GPU. The order is rotated every round, so that the
same model is not always measured first or last.

Outputs: results/fps_rounds.csv (every run) and results/fps_final.csv (median,
min and max per model; speedup = median FPS / the original's median FPS)."""
import argparse, csv, os, statistics, subprocess, sys, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECODER = "p17_compression.codec:decode"
CODEC = "q8_pos16_clip_shN4"
# (name, path under --outputs); the first one is the reference for speedup
MODELS = [
    ("original", "{scene}/ply/point_cloud_29999.ply"),
    ("unpruned_shN4", f"step2/{{scene}}/{CODEC}.p17"),
    ("keep80_ft_shN4", f"step3/keep80/{{scene}}/{CODEC}.p17"),
    ("keep60_ft_shN4", f"step3/keep60/{{scene}}/{CODEC}.p17"),
]


def measure(scene, name, path):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "eval.csv")
        # "--lpips" with no values skips LPIPS, which FPS does not need.
        cmd = [sys.executable, os.path.join(REPO, "evaluate.py"), "--scene", scene,
               "--input", path, "--name", name, "--out", out, "--lpips"]
        if path.endswith(".p17"):
            cmd += ["--decoder", DECODER]
        result = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"evaluate.py failed for {scene} {name}:\n"
                             + result.stdout[-2000:] + result.stderr[-2000:])
        with open(out, newline="") as f:
            return next(csv.DictReader(f))


def write_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", nargs="+", default=["garden", "bicycle"])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--outputs", default="~/p17/outputs")
    p.add_argument("--results", default=os.path.join(REPO, "results"))
    a = p.parse_args()

    root = os.path.expanduser(a.outputs)
    paths = {(s, name): os.path.join(root, rel.format(scene=s))
             for s in a.scenes for name, rel in MODELS}
    missing = [path for path in paths.values() if not os.path.exists(path)]
    if missing:
        raise SystemExit("missing files:\n" + "\n".join(missing))

    names = [name for name, _ in MODELS]
    rounds, final = [], []
    for scene in a.scenes:
        print(f"{scene}: warm-up run (not counted)", flush=True)
        measure(scene, names[0], paths[scene, names[0]])
        for r in range(a.rounds):
            shift = r % len(names)
            for position, name in enumerate(names[shift:] + names[:shift], 1):
                row = measure(scene, name, paths[scene, name])
                rounds.append(dict(scene=scene, name=name, round=r + 1, position=position,
                                   fps=row["fps"], ms_per_frame=row["ms_per_frame"],
                                   psnr=row["psnr"], size_mb=row["size_mb"],
                                   num_gaussians=row["num_gaussians"]))
                print(f"{scene:8s} round {r + 1} {name:15s} {row['fps']:>6s} FPS", flush=True)

        runs = {n: [x for x in rounds if (x["scene"], x["name"]) == (scene, n)] for n in names}
        fps = {n: [float(x["fps"]) for x in runs[n]] for n in names}
        reference = statistics.median(fps[names[0]])
        for n in names:
            median = statistics.median(fps[n])
            final.append(dict(scene=scene, name=n, fps_median=f"{median:.1f}",
                              fps_min=f"{min(fps[n]):.1f}", fps_max=f"{max(fps[n]):.1f}",
                              speedup=f"{median / reference:.2f}", rounds=len(fps[n]),
                              psnr=runs[n][0]["psnr"], size_mb=runs[n][0]["size_mb"],
                              num_gaussians=runs[n][0]["num_gaussians"]))

    for filename, rows in (("fps_rounds.csv", rounds), ("fps_final.csv", final)):
        write_csv(os.path.join(a.results, filename), rows)
        print("wrote", os.path.join(a.results, filename))


if __name__ == "__main__":
    main()
