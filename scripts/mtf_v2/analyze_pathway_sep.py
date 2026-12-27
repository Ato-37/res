#!/usr/bin/env python3
"""Analysis fixed in experiments/2026-12-27_pathway_separation_plan.md. Usage: analyze_pathway_sep.py RUN.jsonl PARITY_MIX.jsonl OUT.json"""
import sys, json
import numpy as np
from scipy import stats
run, par, out = sys.argv[1:4]
L = open(run).read().strip().split("\n"); meta = json.loads(L[0])["meta"]; rows = [json.loads(x) for x in L[1:]]
old = {json.loads(x)["data_id"]: json.loads(x) for x in open(par).read().strip().split("\n")[1:]}
def boot(x, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (20000, len(x)))].mean(1); return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]
def desc(x):
    x = np.asarray(x, float); return {"mean": float(x.mean()), "ci95": boot(x), "p": float(stats.ttest_1samp(x, 0).pvalue)}
M = lambda c: np.array([r["cond"][c]["m"] for r in rows]); A = lambda c: np.array([float(r["cond"][c]["correct"]) for r in rows])
res = {"n": len(rows), "unique_videos": len({r["video"] for r in rows}), "meta_sha": meta["script_sha256"], "plan": meta["plan"]}
res["parity_bad"] = sum(r["cond"]["full"]["answer"] != old[r["data_id"]]["cond"]["full"]["answer"] or r["cond"]["effective"]["answer"] != old[r["data_id"]]["cond"]["effective"]["answer"] for r in rows)
res["parity_max_abs_m"] = float(max(abs(r["cond"][c]["m"] - old[r["data_id"]]["cond"][c]["m"]) for r in rows for c in ("full", "effective")))
res["max_shortfall"] = max(v for r in rows for v in r["shortfall"].values()); res["any_nonzero_shortfall"] = any(v for r in rows for v in r["shortfall"].values())
E = M("effective"); seeds = range(meta["seeds"])
prim = {}
for k in ("VQ", "QL"):
    nm = np.mean([M(f"ko_{k}_null{s}") for s in seeds], 0); D = (E - M(f"ko_{k}")) - (E - nm); prim[k] = {**desc(D), "drop_type": desc(E - M(f"ko_{k}")), "drop_null": desc(E - nm)}
ps = sorted(prim, key=lambda k: prim[k]["p"])
for i, k in enumerate(ps): prim[k]["p_holm"] = float(min(1, max(prim[j]["p"] for j in ps[:i + 1]) * 0 + prim[k]["p"] * (len(ps) - i)))
res["primary_D"] = prim; res["positive_control_ko_all_drop"] = desc(E - M("ko_all"))
res["only_IF_vs_null"] = {**desc((E - M("only_IF")) - (E - np.mean([M(f"only_IF_null{s}") for s in seeds], 0)))}
conds = [c for c in rows[0]["cond"]]; res["accuracy"] = {c: float(A(c).mean() * 100) for c in conds}
res["acc_minus_effective"] = {c: {"mean_pt": float((A(c) - A("effective")).mean() * 100), "ci95_pt": [x * 100 for x in boot(A(c) - A("effective"))]} for c in conds if c not in ("effective",)}
res["margin_minus_effective"] = {c: desc(M(c) - E) for c in conds if c != "effective"}
res["changed_answer_vs_effective"] = {c: int(sum(r["cond"][c]["answer"] != r["cond"]["effective"]["answer"] for r in rows)) for c in conds if c != "effective"}
res["kept_pct_mean"] = {c: float(np.mean([r["kept_pct"][c] for r in rows])) for c in conds}
json.dump(res, open(out, "w"), indent=1)
print("n", res["n"], "parity_bad", res["parity_bad"], "max|dm|", res["parity_max_abs_m"], "shortfall", res["max_shortfall"])
for k, v in prim.items(): print(f"D_{k}: {v['mean']:+.3f} {v['ci95']} p={v['p']:.2g} holm={v['p_holm']:.2g} | drop type {v['drop_type']['mean']:+.3f} null {v['drop_null']['mean']:+.3f}")
print("pos ctrl ko_all drop", res["positive_control_ko_all_drop"]); print("only_IF vs null", res["only_IF_vs_null"])
for c in conds: print(f"{c:16s} acc {res['accuracy'][c]:5.1f} kept {res['kept_pct_mean'][c]:5.1f}", "" if c == "effective" else f"dAcc {res['acc_minus_effective'][c]['mean_pt']:+.1f} {['%.1f'%x for x in res['acc_minus_effective'][c]['ci95_pt']]} dm {res['margin_minus_effective'][c]['mean']:+.2f} changed {res['changed_answer_vs_effective'][c]}")
