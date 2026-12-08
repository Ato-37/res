#!/usr/bin/env python3
"""Analysis fixed in experiments/2026-12-08_pathway_mix_protocol.md.
Usage: analyze_pathway_mix.py --files RUN.jsonl[,RESUME] [--parity STORED_EFFECTIVE.json] [--parity-only] [--out OUT.json]"""
import argparse, json, math, hashlib
import numpy as np
from scipy import stats


def load(files):
    meta, rows = None, {}
    for p in files.split(","):
        lines = open(p).read().strip().split("\n"); m = json.loads(lines[0])["meta"]; meta = meta or m
        assert m["script_sha256"] == meta["script_sha256"]
        for line in lines[1:]:
            r = json.loads(line); assert r["data_id"] not in rows; rows[r["data_id"]] = r
    return meta, [rows[k] for k in sorted(rows)]


def parity(rows, stored):
    """full / effective answers and kept fraction must equal the stored official reproduction, question by question."""
    old = {r["data_id"]: r for r in json.load(open(stored))}; bad = []
    for r in rows:
        o = old[r["data_id"]]
        if r["cond"]["full"]["answer"] != o["base_answer"] or r["cond"]["effective"]["answer"] != o["new_answer"] or abs(r["effective_kept_pct"] - o["attention_amount"]) > 1e-6:
            bad.append(r["data_id"])
    return bad


def boot(x):
    x = np.asarray(x, float); rng = np.random.default_rng(0); means = x[rng.integers(0, len(x), (20000, len(x)))].mean(1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def describe(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "ci95": boot(x), "p": float(stats.ttest_1samp(x, 0).pvalue) if x.std() else None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--files", required=True); ap.add_argument("--parity"); ap.add_argument("--parity-only", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args(); meta, rows = load(a.files); seeds = range(meta["seeds"])
    if a.parity:
        bad = parity(rows, a.parity)
        print(f"parity: {len(rows) - len(bad)}/{len(rows)} identical")
        if len(bad) > 0.01 * len(rows): raise SystemExit(f"parity failed: {bad[:10]}")
    if a.parity_only: return
    assert len(rows) == meta["n"]
    acc = {c: np.array([r["cond"][c]["correct"] for r in rows], float) for c in meta["conds"]}
    dm = {c: np.array([abs(r["cond"][c]["m"] - r["cond"]["full"]["m"]) for r in rows]) for c in meta["conds"] if c != "full"}
    group = lambda d, name: np.mean([d[f"{name}{s}"] for s in seeds], 0)
    acc_mix, acc_rnd, dm_mix, dm_rnd = group(acc, "mix"), group(acc, "random"), group(dm, "mix"), group(dm, "random")
    out = {"n": len(rows), "files_sha256": [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in a.files.split(",")],
           "kept_pct_mean": {c: float(np.mean([r["kept_pct"][c] for r in rows])) for c in meta["conds"]},
           "accuracy_pct": {"full": 100 * acc["full"].mean(), "effective": 100 * acc["effective"].mean(), "mix": 100 * acc_mix.mean(), "random": 100 * acc_rnd.mean(),
                            **{c: 100 * acc[c].mean() for c in meta["conds"] if c[-1].isdigit()}},
           "abs_margin_shift_nat": {"effective": float(dm["effective"].mean()), "mix": float(dm_mix.mean()), "random": float(dm_rnd.mean()), **{c: float(dm[c].mean()) for c in dm if c[-1].isdigit()}},
           "answers_changed_vs_full": {c: float(np.mean([r["cond"][c]["answer"] != r["cond"]["full"]["answer"] for r in rows]) * len(rows)) for c in meta["conds"] if c != "full"},
           "primary_effective_minus_mix_shift": describe(dm["effective"] - dm_mix),  # positive: the mix stays closer to full attention than the effective pathway
           "secondary_accuracy_pt": {"mix_minus_effective": describe(100 * (acc_mix - acc["effective"])), "mix_minus_random": describe(100 * (acc_mix - acc_rnd)),
                                     "effective_minus_full": describe(100 * (acc["effective"] - acc["full"])), "mix_minus_full": describe(100 * (acc_mix - acc["full"]))},
           "secondary_random_minus_mix_shift": describe(dm_rnd - dm_mix)}
    d = max(0.05, 0.2 * out["primary_effective_minus_mix_shift"]["sd"]); c = dm["effective"] - dm_mix; se = c.std(ddof=1) / math.sqrt(len(c))
    out["delta_min_nat"] = d
    out["primary_tost_p"] = float(max(stats.t.sf((c.mean() + d) / se, len(c) - 1), stats.t.cdf((c.mean() - d) / se, len(c) - 1)))
    if a.out: json.dump(out, open(a.out, "x"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
