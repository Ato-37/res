#!/usr/bin/env python3
"""Analysis fixed in experiments/2026-12-27_pathway_swap_plan.md. Usage: analyze_pathway_swap.py RUN.jsonl PARITY_MIX.jsonl OUT.json"""
import sys, json
import numpy as np
from scipy import stats
run, par, out = sys.argv[1:4]; DELTA = 0.157
L = open(run).read().strip().split("\n"); meta = json.loads(L[0])["meta"]; rows = [json.loads(x) for x in L[1:]]
old = {json.loads(x)["data_id"]: json.loads(x) for x in open(par).read().strip().split("\n")[1:]}
def boot(x):
    x = np.asarray(x, float); r = np.random.default_rng(0); m = x[r.integers(0, len(x), (20000, len(x)))].mean(1); return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]
def desc(x):
    x = np.asarray(x, float); return {"mean": float(x.mean()), "ci95": boot(x), "p": float(stats.ttest_1samp(x, 0).pvalue)}
M = lambda c: np.array([r["cond"][c]["m"] for r in rows]); A = lambda c: np.array([float(r["cond"][c]["correct"]) for r in rows])
S = range(meta["seeds"]); res = {"n": len(rows), "unique_videos": len({r["video"] for r in rows}), "plan": meta["plan"], "delta_min": DELTA}
res["parity_bad_answers"] = sum(r["cond"][c]["answer"] != old[r["data_id"]]["cond"][c]["answer"] for r in rows for c in ("full", "effective", "random0", "random1", "random2"))
res["parity_max_abs_m"] = float(max(abs(r["cond"][c]["m"] - old[r["data_id"]]["cond"][c]["m"]) for r in rows for c in ("full", "effective", "random0", "random1", "random2")))
for k in ("swapA", "swapP"):
    req = sum(r["swap"][f"{k}0"]["requested"] for r in rows); got = sum(r["swap"][f"{k}0"]["achieved"] for r in rows); res[f"{k}_achieved_pct"] = 100 * got / req
    res[f"{k}_kept_equals_effective"] = max(abs(r["kept_pct"][f"{k}{s}"] - r["kept_pct"]["effective"]) for r in rows for s in S)
sh = lambda c: np.abs(M(c) - M("full")); eff = sh("effective"); prim = {}
for k in ("swapA", "swapP"):
    x = np.mean([sh(f"{k}{s}") for s in S], 0); D = eff - x; prim[k] = {**desc(D), "shift_eff": float(eff.mean()), "shift_x": float(x.mean())}
ps = sorted(prim, key=lambda k: prim[k]["p"])
for i, k in enumerate(ps): prim[k]["p_holm"] = float(min(1, prim[k]["p"] * (len(ps) - i)))
for k, v in prim.items(): v["verdict"] = "superior" if v["ci95"][0] > 0 else ("noninferior" if v["ci95"][0] > -DELTA else "worse_or_undetermined")
res["primary"] = prim
rnd = np.mean([sh(f"random{s}") for s in S], 0); res["random_shift"] = float(rnd.mean())
res["swap_minus_random_shift"] = {k: desc(np.mean([sh(f"{k}{s}") for s in S], 0) - rnd) for k in ("swapA", "swapP")}
res["swapP_minus_swapA_shift"] = desc(np.mean([sh(f"swapP{s}") for s in S], 0) - np.mean([sh(f"swapA{s}") for s in S], 0))
res["accuracy"] = {k: float(np.mean([A(f"{k}{s}").mean() for s in S]) * 100) for k in ("swapA", "swapP", "random")}; res["accuracy"].update({c: float(A(c).mean() * 100) for c in ("full", "effective")})
res["acc_minus_effective_pt"] = {k: {"mean": float((np.mean([A(f"{k}{s}") for s in S], 0) - A("effective")).mean() * 100), "ci95": [x * 100 for x in boot(np.mean([A(f"{k}{s}") for s in S], 0) - A("effective"))]} for k in ("swapA", "swapP", "random")}
res["acc_by_seed"] = {f"{k}{s}": float(A(f"{k}{s}").mean() * 100) for k in ("swapA", "swapP", "random") for s in S}
res["answers_changed_vs_full"] = {c: int(sum(r["cond"][c]["answer"] != r["cond"]["full"]["answer"] for r in rows)) for c in ["effective"] + [f"{k}{s}" for k in ("swapA", "swapP", "random") for s in S]}
json.dump(res, open(out, "w"), indent=1)
print("n", res["n"], "parity bad", res["parity_bad_answers"], "max|dm|", res["parity_max_abs_m"], "| achieved% A", round(res["swapA_achieved_pct"], 1), "P", round(res["swapP_achieved_pct"], 1), "| kept diff", res["swapA_kept_equals_effective"], res["swapP_kept_equals_effective"])
for k, v in prim.items(): print(f"{k}: eff-x shift {v['mean']:+.3f} {['%.3f'%x for x in v['ci95']]} holm {v['p_holm']:.2g} verdict {v['verdict']} (shift eff {v['shift_eff']:.3f} x {v['shift_x']:.3f})")
print("random shift", round(res["random_shift"], 3), "swap-random", {k: (round(v['mean'], 3), [round(x, 3) for x in v['ci95']]) for k, v in res["swap_minus_random_shift"].items()}); print("P-A", res["swapP_minus_swapA_shift"])
print("acc", {k: round(v, 1) for k, v in res["accuracy"].items()}); print("acc-eff", {k: (round(v['mean'], 1), [round(x, 1) for x in v['ci95']]) for k, v in res["acc_minus_effective_pt"].items()}); print("by seed", {k: round(v, 1) for k, v in res["acc_by_seed"].items()}); print("changed", res["answers_changed_vs_full"])
