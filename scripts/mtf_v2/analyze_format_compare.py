#!/usr/bin/env python3
"""Analysis fixed in experiments/2026-12-08_format_compare_protocol.md.
Usage: analyze_format_compare.py --dev DEV.jsonl --test-aa A.jsonl[,B] --test-st C.jsonl[,D] --out OUT.json [--heldout DIR]"""
import argparse, json, math, glob, os, hashlib
import numpy as np
from scipy import stats

LM = [f"restore_lm{i}" for i in range(10)]
PATHS = ("v2l", "q2l", "v2q"); BOOT = 20000


def load(paths):
    meta, rows = None, {}
    for p in paths.split(","):
        lines = open(p).read().strip().split("\n"); m = json.loads(lines[0])["meta"]; meta = meta or m
        assert m["script_sha256"] == meta["script_sha256"] and m["sets"] == meta["sets"]
        for line in lines[1:]:
            r = json.loads(line); assert r["video"] not in rows, "duplicate video"; rows[r["video"]] = r
    return meta, rows


def boot(x):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    means = x[rng.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def describe(x):
    x = np.asarray(x, float)
    return {"n": len(x), "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "ci95": boot(x)}


def dev_of(f, path, cond):
    return f["cells"][path][cond]["lpt"] - f["normal"]["lpt"]


def cell(rows, fmt, path, delta):
    F = [r["fmt"][fmt] for r in rows]
    full = np.array([abs(dev_of(f, path, "full")) for f in F]); top = np.array([abs(dev_of(f, path, "restore_top10")) for f in F])
    lm = np.array([np.mean([abs(dev_of(f, path, c)) for c in LM]) for f in F]); attn = np.array([abs(dev_of(f, path, "restore_attn")) for f in F])
    con = lm - top; se = con.std(ddof=1) / math.sqrt(len(con))
    changed = lambda c: float(np.mean([f["cells"][path][c]["top1"] != f["normal"]["top1"] for f in F])) * len(F)
    out = {"n": len(F), "abs_full": describe(full), "abs_top10": describe(top), "abs_random": describe(lm), "abs_attn": describe(attn),
           "contrast": describe(con), "attn_minus_top": describe(attn - top),
           "recovery": {"top10": float(1 - top.sum() / full.sum()), "random": float(1 - lm.sum() / full.sum()), "attn": float(1 - attn.sum() / full.sum())},
           "rel_prob_change_full_pct_mean": float(np.mean([(math.exp(dev_of(f, path, "full")) - 1) * 100 for f in F])),
           "top1_changed": {"full": changed("full"), "restore_top10": changed("restore_top10"), "random_mean": float(np.mean([changed(c) for c in LM])), "restore_attn": changed("restore_attn")}}
    out["contrast"]["p"] = float(stats.ttest_1samp(con, 0).pvalue)
    if delta:
        out["contrast"]["tost_p"] = float(max(stats.t.sf((con.mean() + delta) / se, len(con) - 1), stats.t.cdf((con.mean() - delta) / se, len(con) - 1)))
        out["positive_control_pass"] = bool(out["abs_full"]["ci95"][0] > delta)
    return out, full, con


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def parity(rows, heldout, path, short):
    """mc q2l/v2q must reproduce the stored held-out test values."""
    old = {}
    for p in glob.glob(os.path.join(heldout, f"{path}_{short}*.jsonl")):
        for line in open(p):
            try: r = json.loads(line)
            except ValueError: continue
            if "video" in r: old[r["video"]] = r
    worst = 0.0
    for r in rows:
        f = r["fmt"]["mc"]; o = old[r["video"]]; mb = f["normal"]["m"]
        worst = max(worst, abs(mb - o["base_margin"]), *[abs(f["cells"][path][c]["m"] - mb - o["d"][c]) for c in ("full", "restore_top10")])
    return worst


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", required=True); ap.add_argument("--test-aa", required=True); ap.add_argument("--test-st", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--heldout", default=os.path.expanduser("~/external/mtf_v2/outputs/heldout_20261203")); a = ap.parse_args()
    dmeta, dev = load(a.dev); assert dmeta["part"] == "dev" and len(dev) == 30
    _, _, dcon = cell(list(dev.values()), "ff", "v2l", None)
    delta = max(0.05, 0.2 * float(dcon.std(ddof=1)))
    out = {"delta_min": delta, "dev_ff_v2l_contrast_sd": float(dcon.std(ddof=1)), "tasks": {}, "files_sha256": {}}
    family = []
    for task, short, files in (("Action Antonym", "AA", a.test_aa), ("Scene Transition", "ST", a.test_st)):
        meta, byv = load(files); rows = list(byv.values())
        assert meta["part"] == "test" and meta["task"] == task and set(byv) == set(meta["cohort"]) and meta["script_sha256"] == dmeta["script_sha256"]
        for p in files.split(","): out["files_sha256"][os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        par = {p: parity(rows, a.heldout, p, short) for p in ("q2l", "v2q")}
        if max(par.values()) > 0.01: raise SystemExit(f"parity failed {task}: {par}")
        t = {"n": len(rows), "parity_max_abs_diff": par, "cells": {}, "normal": {}}
        for fmt in ("mc", "ff"):
            F = [r["fmt"][fmt] for r in rows]; m = [f["normal"]["m"] for f in F if "m" in f["normal"]]
            t["normal"][fmt] = {"p_top1_mean": float(np.mean([f["p_normal"] for f in F])), "gap12_median": float(np.median([f["gap12"] for f in F])),
                                "gold_beats_foil": int(sum(x > 0 for x in m)), "gold_foil_defined": len(m), "share_gap12_within_delta": float(np.mean([f["gap12"] <= delta for f in F]))}
        for path in PATHS:
            mc, mfull, mcon = cell(rows, "mc", path, delta); ff, ffull, fcon = cell(rows, "ff", path, delta)
            t["cells"][path] = {"mc": mc, "ff": ff, "mc_minus_ff": {"abs_full": describe(mfull - ffull), "contrast": describe(mcon - fcon)}}
            family.append((task, path))
        out["tasks"][task] = t
    adj = holm([out["tasks"][t]["cells"][p]["ff"]["contrast"]["p"] for t, p in family])
    for (t, p), h in zip(family, adj):
        c = out["tasks"][t]["cells"][p]["ff"]; c["contrast"]["holm_p"] = h
        c["supported"] = bool(c["positive_control_pass"] and h < .05 and c["contrast"]["ci95"][0] > 0)
        c["exceeds_delta"] = bool(c["supported"] and c["contrast"]["ci95"][0] > delta)
    json.dump(out, open(a.out, "x"), indent=1)
    print(f"delta_min={delta:.3f}")
    for t, v in out["tasks"].items():
        print(t, "parity", v["parity_max_abs_diff"], v["normal"])
        for p, c in v["cells"].items():
            for f in ("mc", "ff"):
                x = c[f]
                print(f"  {p} {f}: full {x['abs_full']['mean']:.3f} top10 {x['abs_top10']['mean']:.3f} rand {x['abs_random']['mean']:.3f} contrast {x['contrast']['mean']:+.3f} {np.round(x['contrast']['ci95'],3).tolist()} "
                      f"holm {x['contrast'].get('holm_p', float('nan')):.2g} rec top/rand/attn {x['recovery']['top10']:.2f}/{x['recovery']['random']:.2f}/{x['recovery']['attn']:.2f} chg {x['top1_changed']['full']:.0f}->{x['top1_changed']['restore_top10']:.0f}({x['top1_changed']['random_mean']:.1f}) pc {x.get('positive_control_pass')} sup {x.get('supported')}")


if __name__ == "__main__":
    main()
