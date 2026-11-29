"""Step 1: where the bytes go in a 3DGS checkpoint, and what the values look like.

Usage (from the repo root):
    python -m analysis.size_breakdown \
        --ckpt garden=PATH/garden/ckpt_29999_rank0.pt \
        --ckpt bicycle=PATH/bicycle/ckpt_29999_rank0.pt \
        --out results/size_breakdown

Writes:
    <out>/size_breakdown.md     tables you can paste into the report
    <out>/size_breakdown.json   the same numbers, machine-readable
    <out>/fig_*.png             figures
"""

import argparse
import json
import os

import numpy as np

from p17_compression.base import sh_degree_of
from p17_compression.io import load_checkpoint

BYTES_PER_FLOAT = 4

# Plain-language names for each stored attribute.
ATTRIBUTE_NAMES = {
    "means": "Position (x, y, z)",
    "scales": "Scale (size on 3 axes, log)",
    "quats": "Rotation (quaternion)",
    "opacities": "Opacity (logit)",
    "sh0": "Base colour (SH degree 0)",
    "shN": "View-dependent colour (SH degrees 1-3)",
}

# Rows of shN that belong to each SH degree: degree d has 2d + 1 coefficients.
SH_BANDS = {1: slice(0, 3), 2: slice(3, 8), 3: slice(8, 15)}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def size_table(g):
    """Bytes per attribute when stored as float32, as in the baseline file."""
    n = g["means"].shape[0]
    total_values = sum(g[k][0].size for k in ATTRIBUTE_NAMES)
    rows = []
    for key, label in ATTRIBUTE_NAMES.items():
        values = g[key][0].size
        rows.append({
            "attribute": key,
            "label": label,
            "values_per_gaussian": values,
            "bytes_per_gaussian": values * BYTES_PER_FLOAT,
            "total_mb": values * BYTES_PER_FLOAT * n / 1e6,
            "share": values / total_values,
        })
    # Split the view-dependent colour by SH degree, so we can see what
    # dropping a degree saves.
    for degree, rows_slice in SH_BANDS.items():
        values = (rows_slice.stop - rows_slice.start) * 3
        rows.append({
            "attribute": f"shN_degree{degree}",
            "label": f"  of which SH degree {degree}",
            "values_per_gaussian": values,
            "bytes_per_gaussian": values * BYTES_PER_FLOAT,
            "total_mb": values * BYTES_PER_FLOAT * n / 1e6,
            "share": values / total_values,
        })
    return rows, total_values


def percentiles(x, qs=(0, 0.1, 1, 50, 99, 99.9, 100)):
    return {f"p{q:g}": float(v) for q, v in zip(qs, np.percentile(x, qs))}


def attribute_stats(g):
    means = g["means"]
    centre = np.median(means, axis=0)
    dist = np.linalg.norm(means - centre, axis=1)

    scales = np.exp(g["scales"])           # real-world sizes
    opacity = sigmoid(g["opacities"])      # 0..1
    quat_norm = np.linalg.norm(g["quats"], axis=1)

    # Position precision with 16-bit uniform quantisation, per axis:
    # over the full min-max range vs over the central 0.1-99.9 % range.
    full_range = means.max(axis=0) - means.min(axis=0)
    lo, hi = np.percentile(means, [0.1, 99.9], axis=0)
    central_range = hi - lo
    levels_16bit = 2 ** 16 - 1

    # Colour energy per SH degree. The SH basis is orthonormal over the sphere,
    # so the sum of squared coefficients in a band measures how much that band
    # contributes to the colour, averaged over all viewing directions.
    energy = {0: float(np.sum(g["sh0"].astype(np.float64) ** 2))}
    for degree, rows_slice in SH_BANDS.items():
        energy[degree] = float(np.sum(g["shN"][:, rows_slice, :].astype(np.float64) ** 2))
    total_energy = sum(energy.values())

    return {
        "n_gaussians": int(means.shape[0]),
        "sh_degree": sh_degree_of(g),
        "position": {
            "median_centre": centre.tolist(),
            "distance_from_centre": percentiles(dist),
            "full_range_per_axis": full_range.tolist(),
            "central_99.8pct_range_per_axis": central_range.tolist(),
            "step_16bit_full_range": (full_range / levels_16bit).tolist(),
            "step_16bit_central_range": (central_range / levels_16bit).tolist(),
            "share_outside_central_box": float(np.mean(np.any((means < lo) | (means > hi), axis=1))),
        },
        "scale_smallest_axis": percentiles(scales.min(axis=1)),
        "scale_largest_axis": percentiles(scales.max(axis=1)),
        "opacity": percentiles(opacity),
        "opacity_share_below": {f"{t:g}": float(np.mean(opacity < t)) for t in (0.005, 0.01, 0.05, 0.1)},
        "quat_norm": percentiles(quat_norm),
        "sh0": percentiles(g["sh0"].ravel()),
        "shN": percentiles(g["shN"].ravel()),
        "sh_energy_share": {str(d): e / total_energy for d, e in energy.items()},
    }


# --- Report ----------------------------------------------------------------

def fmt(x, digits=3):
    return f"{x:.{digits}g}"


def write_markdown(path, table, total_values, stats_by_scene):
    lines = ["# Size breakdown of the baseline checkpoints", ""]
    first = next(iter(stats_by_scene.values()))
    n = first["n_gaussians"]
    lines += [
        f"Both scenes: {n:,} Gaussians, SH degree {first['sh_degree']}, "
        f"{total_values} float32 values per Gaussian = {total_values * BYTES_PER_FLOAT} bytes "
        f"-> {total_values * BYTES_PER_FLOAT * n / 1e6:.1f} MB of Gaussian data.",
        "",
        "| Attribute | Values / Gaussian | Bytes / Gaussian | MB (float32) | Share of file |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in table:
        lines.append(f"| {r['label']} | {r['values_per_gaussian']} | {r['bytes_per_gaussian']} | "
                     f"{r['total_mb']:.1f} | {100 * r['share']:.1f}% |")
    lines.append("")

    for scene, s in stats_by_scene.items():
        p = s["position"]
        lines += [f"## {scene}", ""]
        lines += ["**Colour energy by SH degree** (share of sum of squared SH coefficients)", "",
                  "| SH degree | Share of colour energy | Share of file |", "|---|---:|---:|"]
        file_share = {"0": 3 / total_values, "1": 9 / total_values,
                      "2": 15 / total_values, "3": 21 / total_values}
        for d, e in s["sh_energy_share"].items():
            lines.append(f"| {d} | {100 * e:.2f}% | {100 * file_share[d]:.1f}% |")
        lines += ["",
                  "**Positions**", "",
                  f"- Distance from median centre: median {fmt(p['distance_from_centre']['p50'])}, "
                  f"99th pct {fmt(p['distance_from_centre']['p99'])}, max {fmt(p['distance_from_centre']['p100'])}",
                  f"- Full range per axis: {', '.join(fmt(v) for v in p['full_range_per_axis'])}",
                  f"- Central 0.1-99.9 % range per axis: {', '.join(fmt(v) for v in p['central_99.8pct_range_per_axis'])}",
                  f"- 16-bit step over full range: {', '.join(fmt(v) for v in p['step_16bit_full_range'])}",
                  f"- 16-bit step over central range: {', '.join(fmt(v) for v in p['step_16bit_central_range'])}",
                  f"- Gaussians outside the central box: {100 * p['share_outside_central_box']:.2f}%",
                  f"- Gaussian size, largest axis: median {fmt(s['scale_largest_axis']['p50'])}; "
                  f"smallest axis: median {fmt(s['scale_smallest_axis']['p50'])}",
                  f"- Largest 16-bit step vs median Gaussian size (largest axis): "
                  f"full range {max(p['step_16bit_full_range']) / s['scale_largest_axis']['p50']:.2f}x, "
                  f"central range {max(p['step_16bit_central_range']) / s['scale_largest_axis']['p50']:.3f}x",
                  "",
                  "**Opacity** (after sigmoid)", "",
                  f"- Median {fmt(s['opacity']['p50'])}",
                  "- Share below threshold: " + ", ".join(
                      f"<{t}: {100 * v:.2f}%" for t, v in s["opacity_share_below"].items()),
                  "",
                  "**Rotation**", "",
                  f"- Quaternion length: median {fmt(s['quat_norm']['p50'])}, "
                  f"range {fmt(s['quat_norm']['p0'])} to {fmt(s['quat_norm']['p100'])} (not normalised)",
                  "",
                  "**Colour value ranges**", "",
                  f"- sh0: {fmt(s['sh0']['p0'])} to {fmt(s['sh0']['p100'])} "
                  f"(0.1-99.9 %: {fmt(s['sh0']['p0.1'])} to {fmt(s['sh0']['p99.9'])})",
                  f"- shN: {fmt(s['shN']['p0'])} to {fmt(s['shN']['p100'])} "
                  f"(0.1-99.9 %: {fmt(s['shN']['p0.1'])} to {fmt(s['shN']['p99.9'])})",
                  ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# --- Figures ---------------------------------------------------------------

SERIES = ["#257de0", "#f47230"]          # reference palette slots 1-2
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.label.set_color(TEXT_2)
    ax.xaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


def make_figures(out_dir, table, gaussians_by_scene, stats_by_scene):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Share of file per attribute (identical for both scenes).
    main_rows = [r for r in table if not r["attribute"].startswith("shN_degree")]
    main_rows.sort(key=lambda r: r["share"])
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
    y = np.arange(len(main_rows))
    ax.barh(y, [100 * r["share"] for r in main_rows], color=SERIES[0], height=0.6)
    ax.set_yticks(y, [r["label"] for r in main_rows])
    for yi, r in zip(y, main_rows):
        ax.text(100 * r["share"] + 1, yi, f"{100 * r['share']:.0f}%", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Share of baseline file (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Where the bytes go: one Gaussian = 59 float32 values", fontsize=10, loc="left")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_size_breakdown.png"))
    plt.close(fig)

    # 2. Colour energy per SH degree, per scene.
    degrees = ["0", "1", "2", "3"]
    file_pct = [3, 9, 15, 21]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
    x = np.arange(len(degrees))
    width = 0.36
    for i, (scene, s) in enumerate(stats_by_scene.items()):
        vals = [100 * s["sh_energy_share"][d] for d in degrees]
        bars = ax.bar(x + (i - 0.5) * width, vals, width=width - 0.03, color=SERIES[i], label=scene)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [f"Degree {d}\n({100 * f / 59:.0f}% of file)" for d, f in zip(degrees, file_pct)])
    ax.set_ylabel("Share of colour energy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Colour energy by SH degree vs bytes it costs", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_sh_energy.png"))
    plt.close(fig)

    # 3. Opacity distribution.
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=200)
    bins = np.linspace(0, 1, 51)
    for i, (scene, g) in enumerate(gaussians_by_scene.items()):
        ax.hist(sigmoid(g["opacities"]), bins=bins, histtype="step", linewidth=2,
                color=SERIES[i], label=scene, weights=np.full(g["opacities"].shape, 100 / g["opacities"].size))
    ax.set_xlabel("Opacity (0 = invisible, 1 = solid)")
    ax.set_ylabel("Share of Gaussians (%)")
    ax.set_title("Opacity distribution", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_opacity.png"))
    plt.close(fig)

    # 4. How far Gaussians sit from the scene centre (log scale).
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=200)
    for i, (scene, g) in enumerate(gaussians_by_scene.items()):
        centre = np.median(g["means"], axis=0)
        dist = np.linalg.norm(g["means"] - centre, axis=1)
        bins = np.logspace(-2, np.log10(dist.max() * 1.01), 60)
        ax.hist(dist, bins=bins, histtype="step", linewidth=2, color=SERIES[i], label=scene,
                weights=np.full(dist.shape, 100 / dist.size))
    ax.set_xscale("log")
    ax.set_xlabel("Distance from scene centre (scene units, log scale)")
    ax.set_ylabel("Share of Gaussians (%)")
    ax.set_title("Position spread: a dense centre and a long tail of distant Gaussians", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_position_spread.png"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", action="append", required=True, help="scene=path/to/ckpt.pt (repeatable)")
    parser.add_argument("--out", default="results/size_breakdown")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    gaussians, stats = {}, {}
    for item in args.ckpt:
        scene, path = item.split("=", 1)
        print(f"loading {scene}: {path}")
        gaussians[scene] = load_checkpoint(path)
        stats[scene] = attribute_stats(gaussians[scene])

    table, total_values = size_table(next(iter(gaussians.values())))
    write_markdown(os.path.join(args.out, "size_breakdown.md"), table, total_values, stats)
    with open(os.path.join(args.out, "size_breakdown.json"), "w", encoding="utf-8") as f:
        json.dump({"size_table": table, "stats": stats}, f, indent=2)
    if not args.no_figures:
        make_figures(args.out, table, gaussians, stats)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
