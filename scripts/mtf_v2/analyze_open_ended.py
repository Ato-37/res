#!/usr/bin/env python3
"""Analysis for the free-form extension (fixed in experiments/2026-12-07_open_ended_extension_plan.md).

Per video (gold-vs-foil first-token log-odds m; dev_c = m_c - m_normal):
  contrast = mean_j |dev_restore_lm_j| - |dev_restore_top10|   (positive: frozen top 10 stays closer to normal than matched random heads)
  positive control = |dev_full|; attention control contrast = |dev_restore_attn| - |dev_restore_top10|
PRIMARY uses the model's own normal top-1 first token (log-prob change; gold-free, as Map the Flow App. B.1); gold/foil margin is secondary. --min_mass (default 0 = all videos) only filters on the gold/foil mass.
--delta is the practical threshold (nat); with --derive_delta it is printed from the data (use dev only), never tuned on test.
Usage: analyze_open_ended.py --files A.jsonl [B.jsonl ...] --out OUT.json [--min_mass 0.5] [--delta 0.3] [--derive_delta]
"""
import argparse, json, math, pathlib
import numpy as np
from scipy import stats
from analyze_frozen_heldout import holm, read_jsonl, video_boot_ci

LM = [f"restore_lm{i}" for i in range(10)]


def video_table(rows, min_mass):
    keep = [r for r in rows if r["mass"]["normal"] >= min_mass]
    dev = lambda r, c: r["lpt"][c] - r["lpt"]["normal"]  # PRIMARY: own-top-1-token log-prob change (paper App. B.1 style, gold-free)
    gf = lambda r, c: r["d"][c] - r["mb"]  # secondary: gold-vs-foil margin deviation
    t = {"contrast": [np.mean([abs(dev(r, c)) for c in LM]) - abs(dev(r, "restore_top10")) for r in keep],
         "attn_contrast": [abs(dev(r, "restore_attn")) - abs(dev(r, "restore_top10")) for r in keep],
         "abs_full": [abs(dev(r, "full")) for r in keep], "abs_top10": [abs(dev(r, "restore_top10")) for r in keep],
         "abs_lm": [float(np.mean([abs(dev(r, c)) for c in LM])) for r in keep],
         "gf_contrast": [np.mean([abs(gf(r, c)) for c in LM]) - abs(gf(r, "restore_top10")) for r in keep], "gf_abs_full": [abs(gf(r, "full")) for r in keep],
         "rel_full_pct": [(math.exp(dev(r, "full")) - 1) * 100 for r in keep],
         "abs_block_top10": [abs(dev(r, "block_top10")) for r in keep],
         "top1_changed_full": [r["top1"]["full"] != r["top1"]["normal"] for r in keep],
         "top1_changed_top10": [r["top1"]["restore_top10"] != r["top1"]["normal"] for r in keep],
         "top1_changed_lm": [float(np.mean([r["top1"][c] != r["top1"]["normal"] for c in LM])) for r in keep]}
    return keep, {k: np.asarray(v, dtype=float) for k, v in t.items()}


def summarize(x, delta=None):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return {"n": n}
    m = float(x.mean()); sd = float(x.std(ddof=1)); se = sd / math.sqrt(n); tcrit = stats.t.ppf(0.975, n - 1)
    out = {"n": n, "mean": m, "sd": sd, "boot95": video_boot_ci(x), "t95": [m - tcrit * se, m + tcrit * se], "p_two_sided": float(stats.ttest_1samp(x, 0.0).pvalue)}
    if delta:  # TOST of |effect| < delta (two one-sided t tests); equivalent if both p < .05
        p_lo = stats.t.sf((m + delta) / se, n - 1); p_hi = stats.t.cdf((m - delta) / se, n - 1)
        out.update(delta=delta, tost_p=float(max(p_lo, p_hi)), exceeds_plus_delta_lower=bool(out["t95"][0] > delta))
    return out


def derive_delta(keep, t):
    mb = np.array([abs(r["mb"]) for r in keep]); sd = float(np.std(t["contrast"], ddof=1))
    return {"a_share_within_0.3": float((mb <= 0.3).mean()), "a_share_within_0.5": float((mb <= 0.5).mean()),
            "b_0.2_sd_of_contrast": 0.2 * sd, "n": len(keep), "note": "choose delta_min from these before any test-part run; rule (c) noise floor = 0 for identical forwards"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--files", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min_mass", type=float, default=0.0); ap.add_argument("--delta", type=float, default=None); ap.add_argument("--derive_delta", action="store_true")
    a = ap.parse_args(); out = {"min_mass": a.min_mass, "delta": a.delta, "cells": {}}; pvals = []
    for f in a.files:
        meta, rows = read_jsonl(pathlib.Path(f)); name = f"{meta['path']}-{meta.get('scope', 'question')}-{meta['part']}"
        ids = [r["video"] for r in rows]
        if len(set(ids)) != len(ids): raise SystemExit(f"{f}: duplicate videos")
        keep, t = video_table(rows, a.min_mass)
        cell = {"requested": len(meta["cohort"]) if meta.get("n", 0) == 0 else meta["n"], "effective": len(rows), "kept_mass": len(keep), "normal_mass_mean": float(np.mean([r["mass"]["normal"] for r in rows])),
                "normal_gold_wins": float(np.mean([r["mb"] > 0 for r in rows])),
                "contrast": summarize(t["contrast"], a.delta), "attn_contrast": summarize(t["attn_contrast"], a.delta),
                "abs_full": summarize(t["abs_full"]), "abs_top10": summarize(t["abs_top10"]), "abs_lm": summarize(t["abs_lm"]), "abs_block_top10": summarize(t["abs_block_top10"]), "gf_contrast": summarize(t["gf_contrast"]), "gf_abs_full": summarize(t["gf_abs_full"]), "rel_full_pct": summarize(t["rel_full_pct"]),
                "top1_changed": {k: float(t[k].mean()) if len(keep) else None for k in ("top1_changed_full", "top1_changed_top10", "top1_changed_lm")}}
        if a.derive_delta and len(keep) > 2: cell["derive_delta"] = derive_delta(keep, t)
        if a.delta and "p_two_sided" in cell["contrast"]: pvals.append((name, cell["contrast"]["p_two_sided"]))
        out["cells"][name] = cell
    if pvals:
        for (name, _), h in zip(pvals, holm([p for _, p in pvals])): out["cells"][name]["contrast"]["holm_p"] = h
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    for k, c in out["cells"].items():
        s = c["contrast"]
        print(f"{k}: n={c['effective']} kept={c['kept_mass']} contrast={s.get('mean', float('nan')):+.3f} boot={s.get('boot95')} |full|={c['abs_full'].get('mean', float('nan')):.3f} top1chg full/top10/lm={c['top1_changed']}")


if __name__ == "__main__":
    main()
