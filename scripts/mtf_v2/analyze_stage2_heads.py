"""Stage-2 analysis (protocol experiments/2026-12-17_stage2_heads_protocol.md). Pooled dev+test, video = unit, order-balanced accuracy.
Primary: C-E_C, D10-E_D10, D100-E_D100 (bootstrap 95%, sign-flip p, Holm over 3). Secondary: each set - base, B_all - base, per part, per task."""
import argparse, hashlib, json
import numpy as np
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dev", type=Path, required=True); ap.add_argument("--test", type=Path, required=True); ap.add_argument("--sets", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
def load(p):
    L = p.read_text().splitlines(); m = json.loads(L[0])["meta"]; R = [json.loads(x) for x in L[1:]]
    assert len({(r["task"], r["video"]) for r in R}) == len(R) == len(m["cohort"]); assert m["sets_sha256"] == hashlib.sha256(a.sets.read_bytes()).hexdigest() and m["beta"] == 1.0
    return m, R
(md, Rd), (mt, Rt) = load(a.dev), load(a.test); R = Rd + Rt; part = np.array([0] * len(Rd) + [1] * len(Rt)); task = np.array([r["task"] for r in R])
conds = ["base"] + md["sets"]; assert md["sets"] == mt["sets"]
acc = {c: np.array([np.mean([o[c]["pred"] == o["gold"] for o in r["orders"]]) for r in R]) for c in conds}
chg = {c: float(np.mean([np.mean([o[c]["pred"] != o["base"]["pred"] for o in r["orders"]]) for r in R]) * 100) for c in conds[1:]}
rng = np.random.default_rng(0)
def contrast(x, y, idx=None):
    d = (x - y) if idx is None else (x - y)[idx]; n = len(d); obs = d.mean()
    boots = np.sort(rng.choice(d, (20000, n)).mean(1)); signs = rng.choice([-1, 1], (20000, n)); p = ((np.abs((signs * d).mean(1)) >= abs(obs) - 1e-12).sum() + 1) / 20001
    return {"n": n, "diff_pp": 100 * obs, "ci95_pp": [100 * boots[500], 100 * boots[19500]], "p_signflip": float(p), "up": int((d > 0).sum()), "down": int((d < 0).sum())}
prim = {f"{h}-{e}": contrast(acc[h], acc[e]) for h, e in [("C", "E_C"), ("D10", "E_D10"), ("D100", "E_D100")]}
order = sorted(prim, key=lambda k: prim[k]["p_signflip"]); run = 0
for i, k in enumerate(order): run = max(run, min(1, (3 - i) * prim[k]["p_signflip"])); prim[k]["p_holm3"] = run
out = {"n_dev": len(Rd), "n_test": len(Rt), "dev_sha256": hashlib.sha256(a.dev.read_bytes()).hexdigest(), "test_sha256": hashlib.sha256(a.test.read_bytes()).hexdigest(),
       "accuracy": {c: 100 * float(acc[c].mean()) for c in conds}, "answers_changed_pct": chg, "primary_head_minus_random": prim,
       "vs_base": {c: contrast(acc[c], acc["base"]) for c in conds[1:]},
       "by_part_vs_base": {nm: {c: contrast(acc[c], acc["base"], part == i) for c in conds[1:]} for i, nm in enumerate(["dev", "test"])},
       "by_part_primary": {nm: {f"{h}-{e}": contrast(acc[h], acc[e], part == i) for h, e in [("C", "E_C"), ("D10", "E_D10"), ("D100", "E_D100")]} for i, nm in enumerate(["dev", "test"])},
       "per_task_accuracy": {t: {c: 100 * float(acc[c][task == t].mean()) for c in conds} for t in sorted(set(task))}}
with a.out.open("x") as f: json.dump(out, f, indent=1)
print({c: round(v, 2) for c, v in out["accuracy"].items()}); print("changed", {c: round(v, 1) for c, v in chg.items()})
for k, v in prim.items(): print("PRIMARY", k, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], "p", round(v["p_signflip"], 4), "holm", round(v["p_holm3"], 4), v["up"], v["down"])
for c, v in out["vs_base"].items(): print("vs base", c, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], round(v["p_signflip"], 4))
for nm in ["dev", "test"]:
    print(nm, {k: round(v["diff_pp"], 2) for k, v in out["by_part_primary"][nm].items()}, "| vs base", {c: round(v["diff_pp"], 2) for c, v in out["by_part_vs_base"][nm].items()})
for t, v in out["per_task_accuracy"].items(): print(t, {c: round(x, 1) for c, x in v.items()})
