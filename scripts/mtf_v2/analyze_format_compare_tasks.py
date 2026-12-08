#!/usr/bin/env python3
"""Analysis fixed in experiments/2026-12-08_more_tasks_protocol.md (three untouched TVBench tasks).
Usage: analyze_format_compare_tasks.py --dev DEV30_AA.jsonl --files "AS.jsonl" "MD.jsonl" "OC.jsonl" --out OUT.json"""
import argparse, json, os, hashlib
import numpy as np
from analyze_format_compare import load, cell, holm, describe

TASKS = ("Action Sequence", "Moving Direction", "Object Count")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", required=True); ap.add_argument("--files", nargs=3, required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    _, dev = load(a.dev); assert len(dev) == 30
    _, _, dcon = cell(list(dev.values()), "ff", "v2l", None); delta = max(0.05, 0.2 * float(dcon.std(ddof=1)))
    out = {"delta_min": delta, "tasks": {}, "files_sha256": {}}; fam = {"mc": [], "ff": []}
    for task, f in zip(TASKS, a.files):
        meta, byv = load(f); rows = list(byv.values()); assert meta["task"] == task and meta["part"] == "test" and set(byv) == set(meta["cohort"])
        out["files_sha256"][os.path.basename(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
        t = {"n": len(rows), "cells": {}, "normal": {}}
        for fmt in ("mc", "ff"):
            F = [r["fmt"][fmt] for r in rows]; m = [x["normal"]["m"] for x in F if "m" in x["normal"]]
            t["normal"][fmt] = {"p_top1_mean": float(np.mean([x["p_normal"] for x in F])), "gold_beats_foils": int(sum(v > 0 for v in m)), "defined": len(m)}
        for path in ("v2l", "q2l", "v2q"):
            mc, mfull, mcon = cell(rows, "mc", path, delta); ff, ffull, fcon = cell(rows, "ff", path, delta)
            t["cells"][path] = {"mc": mc, "ff": ff, "mc_minus_ff": {"abs_full": describe(mfull - ffull), "contrast": describe(mcon - fcon)}}
            fam["ff"].append((task, path))
            if path != "v2l": fam["mc"].append((task, path))
        out["tasks"][task] = t
    for fmt, keys in fam.items():
        adj = holm([out["tasks"][t]["cells"][p][fmt]["contrast"]["p"] for t, p in keys])
        for (t, p), h in zip(keys, adj):
            c = out["tasks"][t]["cells"][p][fmt]; c["contrast"]["holm_p"] = h; c["holm_family_size"] = len(keys)
            c["supported"] = bool(c["positive_control_pass"] and h < .05 and c["contrast"]["ci95"][0] > 0)
    json.dump(out, open(a.out, "x"), indent=1)
    for t, v in out["tasks"].items():
        print(t, v["normal"])
        for p, c in v["cells"].items():
            for fmt in ("mc", "ff"):
                x = c[fmt]
                print(f"  {p} {fmt}: full {x['abs_full']['mean']:.3f} contrast {x['contrast']['mean']:+.3f} {np.round(x['contrast']['ci95'], 3).tolist()} holm {x['contrast'].get('holm_p', float('nan')):.2g} pc {x['positive_control_pass']} sup {x.get('supported')}")


if __name__ == "__main__":
    main()
