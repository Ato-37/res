#!/usr/bin/env python3
"""Analysis fixed in experiments/2026-12-28_head_knockout_accuracy_plan.md. Usage: analyze_headblock_acc.py RUN.jsonl OUT.json"""
import sys, json
import numpy as np
run, out = sys.argv[1:3]
L = open(run).read().strip().split("\n"); meta = json.loads(L[0])["meta"]; rows = [json.loads(x) for x in L[1:]]
conds = list(meta["conditions"]); rands = [c for c in conds if c.startswith("q2l_rand")]
def boot(x, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (20000, len(x)))].mean(1); return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]
acc = lambda c, sel=None: np.array([np.mean([o[c]["pred"] == o["gold"] for o in r["orders"]]) * 100 for r in rows if sel is None or r["task"] == sel])
res = {"n_videos": len(rows), "unique": len({(r["task"], r["video"]) for r in rows}), "plan": meta["plan"], "all_two_orders": all(len(r["orders"]) == 2 for r in rows)}
res["accuracy"] = {c: float(acc(c).mean()) for c in conds}
base = acc("base"); res["drop"] = {}
for c in conds[1:]:
    d = base - acc(c); res["drop"][c] = {"mean_pt": float(d.mean()), "ci95": boot(d)}
rd = np.mean([base - acc(c) for c in rands], 0); D = (base - acc("q2l_top10")) - rd
res["primary_D_top10_minus_random"] = {"mean_pt": float(D.mean()), "ci95": boot(D), "rand_drop_mean": float(rd.mean())}
res["rand_by_seed_drop"] = {c: float((base - acc(c)).mean()) for c in rands}
pc = base - acc("q2l_all"); res["positive_control_q2l_all"] = {"mean_pt": float(pc.mean()), "ci95": boot(pc), "passes": bool(boot(pc)[0] > 0 and pc.mean() >= 2)}
p = res["primary_D_top10_minus_random"]; res["verdict"] = "necessary(>+2pt)" if p["ci95"][0] > 2 else ("equivalent_within_(-2,+2)" if p["ci95"][0] > -2 and p["ci95"][1] < 2 else "undetermined")
res["by_task"] = {}
for t in ("Action Sequence", "Scene Transition"):
    b = acc("base", t); Dt = (b - acc("q2l_top10", t)) - np.mean([b - acc(c, t) for c in rands], 0)
    res["by_task"][t] = {"n": int(len(b)), "base": float(b.mean()), "top10": float(acc("q2l_top10", t).mean()), "all": float(acc("q2l_all", t).mean()), "D": float(Dt.mean()), "D_ci95": boot(Dt)}
flip = lambda c: (int(sum(o["base"]["pred"] == o["gold"] and o[c]["pred"] != o["gold"] for r in rows for o in r["orders"])), int(sum(o["base"]["pred"] != o["gold"] and o[c]["pred"] == o["gold"] for r in rows for o in r["orders"])), int(sum(o["base"]["pred"] != o[c]["pred"] for r in rows for o in r["orders"])))
res["flips_correct_to_wrong_wrong_to_correct_changed_of_orders"] = {c: flip(c) for c in conds[1:]}; res["n_orders"] = 2 * len(rows)
res["mean_margin_shift"] = {c: float(np.mean([o[c]["m"] - o["base"]["m"] for r in rows for o in r["orders"]])) for c in conds[1:]}
json.dump(res, open(out, "w"), indent=1)
print("videos", res["n_videos"], "unique", res["unique"], "two orders", res["all_two_orders"])
print("acc", {k: round(v, 1) for k, v in res["accuracy"].items()}); print("drop", {k: (round(v["mean_pt"], 2), [round(x, 2) for x in v["ci95"]]) for k, v in res["drop"].items()})
print("PRIMARY D", round(p["mean_pt"], 2), [round(x, 2) for x in p["ci95"]], "rand drop", round(p["rand_drop_mean"], 2), res["verdict"], "| rand by seed", {k: round(v, 2) for k, v in res["rand_by_seed_drop"].items()})
print("pos ctrl", res["positive_control_q2l_all"]); print("by task", res["by_task"]); print("flips c->w, w->c, changed (of", res["n_orders"], "orders)", res["flips_correct_to_wrong_wrong_to_correct_changed_of_orders"]); print("margin shift", {k: round(v, 2) for k, v in res["mean_margin_shift"].items()})
