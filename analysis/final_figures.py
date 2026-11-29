"""Final figures and summary tables, generated only from the CSVs in results/.

    python -m analysis.final_figures

Writes to results/final/ (each figure as .png and .pdf):
    pareto_psnr          PSNR vs size on disk, with the project target
    pareto_ssim_lpips    the same for SSIM and LPIPS-VGG
    finetune_recovery    PSNR before and after fine-tuning, per pruning level
    fps                  rendering speed (median, min-max of the benchmark rounds)
    summary.md           the numbers behind the figures

The target (>= 5x smaller, < 1 dB PSNR loss) is measured against
results/baseline.csv. The Pareto frontier is computed over every row of
results/eval.csv, separately for each scene and metric."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")
OUT = os.path.join(RESULTS, "final")
SCENES = ["garden", "bicycle"]
CODEC = "q8_pos16_clip_shN4"
X_MIN, X_MAX = 8.2, 290   # MB

SURFACE, INK, INK2, GRID, TARGET = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#efeeea"
# One colour and one marker per kind of model, so colour is never the only cue.
KINDS = {
    "original": ("Original", INK, "*", 190),
    "uncompressed": ("Fine-tuned, not quantised", "#1baf7a", "s", 62),
    "quantised": ("Quantised only", "#2a78d6", "o", 70),
    "combined": ("Fine-tuned + 4-bit shN", "#eb6834", "D", 66),
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
})


def read(name):
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))


def kind_of(name):
    if name == "baseline_ply":
        return "original"
    if name.startswith("finetuned_keep"):
        return "uncompressed"
    if name.startswith("keep") and name.endswith("_ft_" + CODEC):
        return "combined"
    if name.endswith(".p17"):
        return "quantised"
    raise ValueError(f"unknown kind of model in eval.csv: {name}")


def short_name(name):
    if name == "baseline_ply":
        return "Original"
    if name.startswith("keep"):
        return name.split("_")[0].replace("keep", "") + "%"
    return name.removesuffix(".p17").replace("q8_pos16_", "").replace("finetuned_keep", "ft ")


def load_eval():
    rows = read("eval.csv")
    for r in rows:
        r["kind"] = kind_of(r["name"])
        r["size"] = int(r["size_bytes"]) / 1e6
        for k in ("psnr", "psnr_drop", "ssim", "lpips_alex", "lpips_vgg", "compression"):
            r[k] = float(r[k])
    return rows


def frontier(rows, metric, higher_is_better=True):
    """Rows that no other row beats on both size and the metric."""
    sign = 1 if higher_is_better else -1
    best, out = float("-inf"), []
    for r in sorted(rows, key=lambda r: (r["size"], -sign * r[metric])):
        if sign * r[metric] > best:
            best = sign * r[metric]
            out.append(r)
    return out


def save(fig, name):
    for ext in ("png", "pdf"):
        # No timestamp in the PDF, so re-running gives the same file.
        meta = {"CreationDate": None} if ext == "pdf" else None
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def scatter(ax, rows, metric, higher, ylim, labels):
    """Size-vs-metric plot. labels: {row name: (dx, dy, horizontal alignment)} in points."""
    ax.set_xscale("log")
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Size on disk (MB, log scale)")

    front = frontier(rows, metric, higher)
    ax.step([r["size"] for r in front], [r[metric] for r in front], where="post",
            color=INK2, lw=1.4, zorder=2)

    lo, hi = min(ylim), max(ylim)
    for kind, (_, colour, marker, area) in KINDS.items():
        pts = [r for r in rows if r["kind"] == kind and lo <= r[metric] <= hi]
        ax.scatter([r["size"] for r in pts], [r[metric] for r in pts], s=area, c=colour,
                   marker=marker, edgecolors=SURFACE, linewidths=1.2, zorder=4)
    # Never drop a point silently: anything off the axis gets an arrow and its value.
    for r in rows:
        if not lo <= r[metric] <= hi:
            y = lo if r[metric] < lo else hi
            at_bottom = (y == ylim[0])
            ax.annotate(f"{short_name(r['name'])}: {r[metric]:.4g}\n(off scale)",
                        xy=(r["size"], y), xytext=(0, 34 if at_bottom else -34),
                        textcoords="offset points", ha="center",
                        va="bottom" if at_bottom else "top", fontsize=8, color=INK2,
                        arrowprops=dict(arrowstyle="-|>", color=KINDS[r["kind"]][1], lw=1.4))
    for r in rows:
        if r["name"] in labels and lo <= r[metric] <= hi:
            dx, dy, ha = labels[r["name"]]
            ax.annotate(short_name(r["name"]), (r["size"], r[metric]), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center", fontsize=8.5,
                        color=INK, zorder=5)


def legend(fig, y, with_target=False):
    handles = [plt.Line2D([], [], color=c, marker=m, ls="", ms=10 if m == "*" else 7, label=label)
               for label, c, m, _ in KINDS.values()]
    handles.append(plt.Line2D([], [], color=INK2, lw=1.4, label="Pareto frontier"))
    if with_target:
        handles.append(plt.Rectangle((0, 0), 1, 1, fc=TARGET, ec=GRID,
                                     label="Target: at least 5x smaller, under 1 dB loss"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=3, fontsize=9)


def keep_name(k):
    return f"keep{k}_ft_{CODEC}"


def fig_pareto_psnr(rows, baseline):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ylims = {"garden": (24.3, 27.8), "bicycle": (23.5, 26.0)}
    for ax, scene in zip(axes, SCENES):
        floor = float(baseline[scene]["psnr"]) - 1
        limit = int(baseline[scene]["size_bytes"]) / 1e6 / 5
        top = ylims[scene][1]
        ax.add_patch(plt.Rectangle((X_MIN, floor), limit - X_MIN, top - floor,
                                   fc=TARGET, ec="none", zorder=1))
        labels = {"baseline_ply": (0, -15, "center"),
                  "q8_pos16_posclip_sh1.p17": (8, 0, "left"),
                  "q8_pos16_posclip_sh2.p17": (0, -14, "center"),
                  "q8_pos16_posclip_shN4.p17": (8, -5, "left"),
                  keep_name(100): (4, 13, "center"),
                  **{keep_name(k): (-8, 6, "right") for k in (40, 60, 80)}}
        scatter(ax, [r for r in rows if r["scene"] == scene], "psnr", True, ylims[scene], labels)
        ax.set_title(scene.capitalize(), loc="left")
        ax.set_ylabel("Test PSNR (dB), higher is better")
    legend(fig, 1.08, with_target=True)
    fig.tight_layout()
    save(fig, "pareto_psnr")


def fig_pareto_ssim_lpips(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    specs = [("ssim", True, "SSIM, higher is better",
              {"garden": (0.77, 0.87), "bicycle": (0.70, 0.79)}),
             ("lpips_vgg", False, "LPIPS-VGG, lower is better (axis flipped)",
              {"garden": (0.235, 0.12), "bicycle": (0.31, 0.20)})]
    for row_axes, (metric, higher, ylabel, ylims) in zip(axes, specs):
        for ax, scene in zip(row_axes, SCENES):
            labels = {"baseline_ply": (0, -15, "center"),
                      keep_name(100): (4, 13, "center"),
                  **{keep_name(k): (-8, 6, "right") for k in (40, 60, 80)}}
            scatter(ax, [r for r in rows if r["scene"] == scene], metric, higher,
                    ylims[scene], labels)
            ax.set_title(scene.capitalize(), loc="left")
            ax.set_ylabel(ylabel)
    legend(fig, 1.05)
    fig.tight_layout()
    save(fig, "pareto_ssim_lpips")


def fig_finetune(ft, baseline):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, scene in zip(axes, SCENES):
        rows = sorted((r for r in ft if r["scene"] == scene), key=lambda r: float(r["keep"]))
        x = [float(r["keep"]) * 100 for r in rows]
        for col, label, colour, marker in (
                ("psnr_after", "After 5,000 steps of fine-tuning", "#eb6834", "D"),
                ("psnr_before", "Pruned only", "#2a78d6", "o")):
            ax.plot(x, [float(r[col]) for r in rows], color=colour, marker=marker, lw=2, ms=8,
                    mec=SURFACE, mew=1.2, label=label)
        floor = float(baseline[scene]["psnr"]) - 1
        ax.axhline(floor, color=INK2, lw=1.2, label="1 dB below the original")
        ax.set_xticks(x, [f"{v:.0f}%" for v in x])
        ax.set_xlabel("Gaussians kept")
        ax.set_ylabel("Test PSNR (dB)")
        ax.set_title(scene.capitalize(), loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=3, fontsize=9)
    fig.tight_layout()
    save(fig, "finetune_recovery")


FPS_LABELS = {"original": "Original", "unpruned_shN4": "Quantised only (100%)",
              "keep80_ft_shN4": "80% + 4-bit shN", "keep60_ft_shN4": "60% + 4-bit shN"}


def fig_fps(fps):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.0), sharex=True)
    for ax, scene in zip(axes, SCENES):
        rows = [r for r in fps if r["scene"] == scene]
        for i, r in enumerate(rows):
            med, lo, hi = (float(r[k]) for k in ("fps_median", "fps_min", "fps_max"))
            ax.barh(i, med, height=0.5, color="#2a78d6", zorder=3)
            ax.plot([lo, hi], [i, i], color=INK, lw=2, zorder=4)
            ax.text(hi + 4, i, f"{med:.0f}  ({float(r['speedup']):.2f}x)", va="center", fontsize=9)
        ax.set_yticks(range(len(rows)), [FPS_LABELS[r["name"]] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 245)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("FPS: median (bar), min to max (black line)")
        ax.set_title(scene.capitalize(), loc="left")
    fig.tight_layout()
    save(fig, "fps")


def write_summary(rows, baseline, fps, fps_run1, ft):
    out = ["# Final results", "",
           "Generated by `python -m analysis.final_figures` from the CSVs in `results/`. "
           "Do not edit by hand.", "",
           "PSNR drop and compression are relative to `results/baseline.csv` (a negative drop is "
           "an improvement). The LPIPS change is relative to `baseline_ply`. "
           "**Pareto** marks models on the PSNR vs size frontier of all the tested models. "
           "**Target** means at least 5x smaller with under 1 dB PSNR loss.", ""]
    for scene in SCENES:
        sub = [r for r in rows if r["scene"] == scene]
        front = {r["name"] for r in frontier(sub, "psnr")}
        base_lpips = next(r for r in sub if r["kind"] == "original")["lpips_vgg"]
        out += [f"## {scene.capitalize()}: all tested models", "",
                "| Model | Type | MB | Compression | PSNR | PSNR drop | SSIM | LPIPS-Alex | LPIPS-VGG | "
                "VGG change | Pareto | Target |", "|---|---|" + "---:|" * 8 + "---|---|"]
        for r in sorted(sub, key=lambda r: (r["size"], r["name"])):
            ratio = int(baseline[scene]["size_bytes"]) / int(r["size_bytes"])
            met = ratio >= 5 and r["psnr"] > float(baseline[scene]["psnr"]) - 1
            out.append(f"| `{r['name']}` | {KINDS[r['kind']][0]} | {r['size']:.2f} | {ratio:.2f}x | "
                       f"{r['psnr']:.3f} | {r['psnr_drop']:+.3f} | {r['ssim']:.4f} | "
                       f"{r['lpips_alex']:.4f} | {r['lpips_vgg']:.4f} | "
                       f"{100 * (r['lpips_vgg'] / base_lpips - 1):+.1f}% | "
                       f"{'yes' if r['name'] in front else ''} | {'met' if met else ''} |")
        out.append("")

    out += ["## Rendering speed", "",
            "Render only, decoding excluded. Every model was run once per round, back to back, "
            "in a rotated order (`scripts/fps_benchmark.py`).", "",
            "| Scene | Model | Median FPS | Min-max | Speed vs original | Rounds |",
            "|---|---|---:|---:|---:|---:|"]
    out += [f"| {r['scene']} | {FPS_LABELS[r['name']]} | {r['fps_median']} | "
            f"{r['fps_min']}-{r['fps_max']} | {r['speedup']}x | {r['rounds']} |" for r in fps]

    out += ["", "### Repeatability: both benchmark runs", "",
            "The benchmark was run twice with the same script. Run 2 (`fps_final.csv`) gives the "
            "main results and the figure. Before doing it, we decided to use it whatever it showed. "
            "Run 1 (`fps_run1_final.csv`) is kept for comparison. Spread is (max - min) / median.", "",
            "| Scene | Model | Run 1 FPS | Run 2 FPS | Run 1 speed | Run 2 speed | "
            "Run 1 spread | Run 2 spread |", "|---|---|" + "---:|" * 6]
    first = {(r["scene"], r["name"]): r for r in fps_run1}

    def spread(r):
        return (float(r["fps_max"]) - float(r["fps_min"])) / float(r["fps_median"])

    for r in fps:
        r1 = first[r["scene"], r["name"]]
        out.append(f"| {r['scene']} | {FPS_LABELS[r['name']]} | {r1['fps_median']} | {r['fps_median']} | "
                   f"{r1['speedup']}x | {r['speedup']}x | {spread(r1):.1%} | {spread(r):.1%} |")

    out += ["", "## Cost against a fine-tuned, unpruned control", "",
            "Fine-tuning also improves the unpruned model, so part of each gain is extra training. "
            "This table compares the final models with the uncompressed fine-tuned 100% model.", "",
            "| Scene | Kept | Control PSNR | Final PSNR | Loss vs control (dB) |",
            "|---|---:|---:|---:|---:|"]
    by = {(r["scene"], r["name"]): r for r in rows}
    for scene in SCENES:
        control = by[scene, "finetuned_keep100"]["psnr"]
        for k in (100, 80, 60, 40):
            psnr = by[scene, keep_name(k)]["psnr"]
            out.append(f"| {scene} | {k}% | {control:.3f} | {psnr:.3f} | {control - psnr:.3f} |")

    out += ["", "## Pruning and fine-tuning, before quantisation", "",
            "| Scene | Kept | Pruned only | After fine-tuning | Recovered (dB) |",
            "|---|---:|---:|---:|---:|"]
    for r in ft:
        gain = float(r["psnr_after"]) - float(r["psnr_before"])
        out.append(f"| {r['scene']} | {float(r['keep']):.0%} | {float(r['psnr_before']):.3f} | "
                   f"{float(r['psnr_after']):.3f} | {gain:.3f} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = load_eval()
    baseline = {r["scene"]: r for r in read("baseline.csv")}
    fps, ft = read("fps_final.csv"), read("finetune.csv")
    fig_pareto_psnr(rows, baseline)
    fig_pareto_ssim_lpips(rows)
    fig_finetune(ft, baseline)
    fig_fps(fps)
    write_summary(rows, baseline, fps, read("fps_run1_final.csv"), ft)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
