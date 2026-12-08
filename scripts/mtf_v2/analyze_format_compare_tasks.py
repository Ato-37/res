#!/usr/bin/env python3
"""Analysis fixed in experiments/2026-12-08_more_tasks_protocol.md (three untouched TVBench tasks).
Usage: analyze_format_compare_tasks.py --dev DEV30_AA.jsonl --files "AS.jsonl" "MD.jsonl" "OC.jsonl" --out OUT.json"""
import argparse, json, os, hashlib
import numpy as np
from analyze_format_compare import load, cell, holm

TASKS = ("Action Sequence", "Moving Direction", "Object Count")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", required=True); ap.add_argument("--files", nargs=3, required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    _, dev = load(a.dev); assert len(dev) == 30
    _, _, dcon = cell(list(dev.values()), "ff", "v2l", None); delta = max(0.05, 0.2 * float(dcon.std(ddof=1)))
    out = {"delta_min": delta, "tasks": {}, "files_sha256": {}}; family = []
    for task, f in zip(TASKS, a.files):
        meta, byv = load(f); rows = list(byv.values()); assert meta["task"] == task and meta["part"] == "test" and set(byv) == set(meta["cohort"])
        for fp in f.split(","): out["files_sha256"][os.path.basename(fp)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()  # f may be comma-joined shards
        F = [r["fmt"]["mc"] for r in rows]
        t = {"n": len(rows), "cells": {}, "normal": {"p_top1_mean": float(np.mean([x["p_normal"] for x in F])), "correct": int(sum(x["normal"]["m"] > 0 for x in F))}}
        for path in ("q2l", "v2q"):
            c = cell(rows, "mc", path, delta)[0]
            c["correct"] = {k: int(sum(x["cells"][path][k]["m"] > 0 for x in F)) for k in ("full", "restore_top10", "restore_attn")}
            t["cells"][path] = c; family.append((task, path))
        out["tasks"][task] = t
    adj = holm([out["tasks"][t]["cells"][p]["contrast"]["p"] for t, p in family])
    for (t, p), h in zip(family, adj):
        c = out["tasks"][t]["cells"][p]; c["contrast"]["holm_p"] = h
        c["supported"] = bool(c["positive_control_pass"] and h < .05 and c["contrast"]["ci95"][0] > 0)
    json.dump(out, open(a.out, "x"), indent=1)
    for t, v in out["tasks"].items():
        print(t, v["n"], v["normal"])
        for p, x in v["cells"].items():
            print(f"  {p}: full {x['abs_full']['mean']:.3f} contrast {x['contrast']['mean']:+.3f} {np.round(x['contrast']['ci95'], 3).tolist()} holm {x['contrast']['holm_p']:.2g} changed {x['top1_changed']['full']:.0f}->{x['top1_changed']['restore_top10']:.0f}({x['top1_changed']['random_mean']:.1f}) pc {x['positive_control_pass']} sup {x['supported']}")


if __name__ == "__main__":
    main()
