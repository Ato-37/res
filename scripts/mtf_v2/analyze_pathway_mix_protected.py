#!/usr/bin/env python3
"""Analysis fixed in experiments/2026-12-09_pathway_mix_protected_protocol.md.
Usage: analyze_pathway_mix_protected.py --files RUN.jsonl[,RESUME] --ref OLD_aa_full.jsonl [--parity STORED] [--parity-only] [--out OUT.json]
--ref holds the unprotected mix{seed} and random{seed} of the same questions (2026-12-08 run); only used when this run's share equals the old share (30/43)."""
import argparse, json, math, hashlib
import numpy as np
from scipy import stats
from analyze_pathway_mix import load, parity, boot, describe


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--files", required=True); ap.add_argument("--ref"); ap.add_argument("--parity"); ap.add_argument("--parity-only", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args(); meta, rows = load(a.files); seeds = range(meta["seeds"])
    if a.parity:
        bad = parity(rows, a.parity); print(f"parity: {len(rows) - len(bad)}/{len(rows)} identical")
        if len(bad) > 0.01 * len(rows): raise SystemExit(f"parity failed: {bad[:10]}")
    if a.parity_only: return
    assert len(rows) == meta["n"]
    ref = {r["data_id"]: r for r in load(a.ref)[1]} if a.ref else {}
    shift = lambda rs, c: np.array([abs(r["cond"][c]["m"] - r["cond"]["full"]["m"]) for r in rs])
    acc = lambda rs, c: np.array([r["cond"][c]["correct"] for r in rs], float)
    mixP = np.mean([shift(rows, f"mixP{s}") for s in seeds], 0); eff = shift(rows, "effective")
    out = {"n": len(rows), "share": meta["share"], "protected_heads": meta["protected_heads"], "files_sha256": [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in a.files.split(",")],
           "kept_pct_mean": {c: float(np.mean([r["kept_pct"][c] for r in rows])) for c in meta["conds"]},
           "accuracy_pct": {"full": 100 * acc(rows, "full").mean(), "effective": 100 * acc(rows, "effective").mean(), "mixP": 100 * np.mean([acc(rows, f"mixP{s}") for s in seeds]),
                            **{f"mixP{s}": 100 * acc(rows, f"mixP{s}").mean() for s in seeds}},
           "abs_margin_shift_nat": {"effective": float(eff.mean()), "mixP": float(mixP.mean()), **{f"mixP{s}": float(shift(rows, f"mixP{s}").mean()) for s in seeds}},
           "answers_changed_vs_full": {c: float(np.mean([r["cond"][c]["answer"] != r["cond"]["full"]["answer"] for r in rows]) * len(rows)) for c in meta["conds"] if c != "full"},
           "protected_cells_removed_in_pooled_mix_mean": float(np.mean([r["protected_cells_removed_in_pooled_mix"] for r in rows])),
           "primary_effective_minus_mixP_shift": describe(eff - mixP)}  # positive: protected mix is closer to full attention than the effective pathway
    d = max(0.05, 0.2 * out["primary_effective_minus_mixP_shift"]["sd"]); c = eff - mixP
    out["delta_min_nat"] = d
    # non-inferiority gate for stage 2: lower 95% bound of (effective - mixP) above -delta_min
    out["gate_noninferior"] = bool(out["primary_effective_minus_mixP_shift"]["ci95"][0] > -d)
    out["gate_superior"] = bool(out["primary_effective_minus_mixP_shift"]["ci95"][0] > 0)
    if ref and abs(meta["share"] - 30 / 43) < 1e-9:
        rr = [ref[r["data_id"]] for r in rows]; mixU = np.mean([shift(rr, f"mix{s}") for s in seeds], 0); rnd = np.mean([shift(rr, f"random{s}") for s in seeds], 0)
        out["unprotected_mix_shift_nat"] = float(mixU.mean()); out["random_shift_nat"] = float(rnd.mean())
        out["secondary_unprotected_minus_protected_shift"] = describe(mixU - mixP)
        out["secondary_random_minus_mixP_shift"] = describe(rnd - mixP)
        out["accuracy_pct"]["unprotected_mix"] = 100 * np.mean([acc(rr, f"mix{s}") for s in seeds]); out["accuracy_pct"]["random"] = 100 * np.mean([acc(rr, f"random{s}") for s in seeds])
    if a.out: json.dump(out, open(a.out, "x"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
