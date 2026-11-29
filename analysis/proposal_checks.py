"""Reproduce the numbers in the report's 'Changes from the proposal' section from results/.

    python -m analysis.proposal_checks

These were calculated after the experiments. The published PSNRs are the ones listed
in the proposal."""
import csv, math, os
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "")
rd = lambda f: list(csv.DictReader(open(R + f, newline="")))
E = {(r["scene"], r["name"]): r for r in rd("eval.csv")}
P = {(r["scene"], round(float(r["keep"]) * 100)): r for r in rd("prune_only.csv")}
B = {r["scene"]: r for r in rd("baseline.csv")}
V = rd("final/visual_views.csv")
C = "q8_pos16_clip_shN4"; f = float
pub = {"garden": 27.41, "bicycle": 25.25}   # published values, as listed in the proposal
for s in ("garden", "bicycle"):
    base = f(E[s, "baseline_ply"]["psnr"])
    print(f"\n##### {s}")
    print(f"Gate 2: ours {f(B[s]['psnr']):.3f}, published {pub[s]}, difference {f(B[s]['psnr']) - pub[s]:+.3f} dB (tolerance 0.3)")
    print("P1: MB saved per dB lost (both against the re-evaluated original)")
    for k in (80, 60, 40, 20):
        r = P[s, k]; d = f(P[s, 100]["psnr"]) - f(r["psnr"])
        print(f"   C  prune only {k}%: saves {236 - f(r['est_size_mb']):.1f} MB, loses {d:.3f} dB -> {(236 - f(r['est_size_mb'])) / d:.0f} MB/dB")
    for n in ("q8_pos16", "q8_pos16_posclip", "q8_pos16_clip", "q8_pos16_clip_shN6", C, "q8_pos16_posclip_shN4", "q8_pos16_posclip_sh2", "q8_pos16_posclip_sh1"):
        r = E[s, n + ".p17"]; d = base - f(r["psnr"])
        print(f"   {'E+D' if 'sh2' in n or 'sh1' in n else 'D  '} {n}: saves {236 - f(r['size_mb']):.1f} MB, loses {d:.3f} dB -> {(236 - f(r['size_mb'])) / d:.0f} MB/dB")
    a, b = E[s, "q8_pos16_posclip.p17"], E[s, "q8_pos16_posclip_sh2.p17"]
    ds, dp = f(a["size_mb"]) - f(b["size_mb"]), f(a["psnr"]) - f(b["psnr"])
    print(f"   extra effect of dropping degree 3 after 8-bit quantisation: {ds:.2f} MB for {dp:.3f} dB -> {ds / dp:.1f} MB/dB")
    print("P2: final models:", [(k, E[s, f'keep{k}_ft_{C}']["compression"], E[s, f'keep{k}_ft_{C}']["psnr_drop"]) for k in (100, 80, 60, 40)])
    lo, hi = E[s, f"keep60_ft_{C}"], E[s, f"keep40_ft_{C}"]
    x0, x1, y0, y1 = f(lo["compression"]), f(hi["compression"]), f(lo["psnr_drop"]), f(hi["psnr_drop"])
    print("   ratio at 1 dB:", f"{x0 + (1 - y0) / (y1 - y0) * (x1 - x0):.2f}x (linear in ratio, 60%-40%)" if y0 < 1 < y1 else f"not bracketed; largest tested is {x1}x at {y1} dB")
    rows = [r for r in V if r["scene"] == s]; n = math.ceil(0.1 * len(rows))
    worst = lambda m: sum(sorted(f(r[m]) for r in rows)[:n]) / n
    print(f"P3: worst decile = mean of the lowest {n} of {len(rows)} per-view PSNRs")
    for m in ("80% + 4-bit shN", "60% + 4-bit shN"):
        mean = sum(f(r["Original"]) - f(r[m]) for r in rows) / len(rows)
        print(f"   {m}: original {worst('Original'):.3f}, model {worst(m):.3f}, worst-decile loss {worst('Original') - worst(m):+.3f}, mean loss {mean:+.3f}")
print("\n##### lossless (arm B) sizes")
for r in rd("step2/sizes.csv"):
    if r["config"].startswith("lossless"): print("  ", r["scene"], r["config"], r["size_mb"], r["ratio"], "enc", r["encode_s"], "dec", r["decode_s"])
