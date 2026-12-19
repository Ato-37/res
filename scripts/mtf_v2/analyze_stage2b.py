"""Stage-2b analysis (protocol experiments/2026-12-18_stage2b_controls_protocol.md). Pooled dev+test, video = unit, order-balanced accuracy.
Primary (Holm over 4): C-C_dir, C-C_vid, C-E_norm, D90-E_D90. Secondary: vs base, per part, per task, changed %, enorm scale, parity of C with stage 2."""
import argparse, hashlib, json
import numpy as np
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ["dev", "test", "sets", "s2dev", "s2test", "out"]: ap.add_argument("--" + k, type=Path, required=True)
a = ap.parse_args()
def load(p):
    L = p.read_text().splitlines(); m = json.loads(L[0])["meta"]; R = [json.loads(x) for x in L[1:]]
    assert len({(r["task"], r["video"]) for r in R}) == len(R) == len(m["cohort"])
    return m, R
(md, Rd), (mt, Rt) = load(a.dev), load(a.test)
for m in (md, mt): assert m["sets_sha256"] == hashlib.sha256(a.sets.read_bytes()).hexdigest() and m["beta"] == 1.0
R = Rd + Rt; part = np.array([0] * len(Rd) + [1] * len(Rt)); task = np.array([r["task"] for r in R])
conds = ["base", "C", "C_dir", "C_vid", "E_norm", "D90", "E_D90"]
acc = {c: np.array([np.mean([o[c]["pred"] == o["gold"] for o in r["orders"]]) for r in R]) for c in conds}
chg = {c: float(np.mean([np.mean([o[c]["pred"] != o["base"]["pred"] for o in r["orders"]]) for r in R]) * 100) for c in conds[1:]}
sc = [o["enorm_scale_median"] for r in R for o in r["orders"]]
# parity of C and base with stage 2
s2 = {}
for p in (a.s2dev, a.s2test):
    for x in p.read_text().splitlines()[1:]:
        r = json.loads(x); s2[(r["task"], r["video"])] = r
mis = {"C": 0, "base": 0}; tot = 0
for r in R:
    q = s2[(r["task"], r["video"])]
    assert len(q["orders"]) == len(r["orders"])
    for o, p in zip(r["orders"], q["orders"]):
        assert o["order"] == p["order"]; tot += 1
        for c in mis: mis[c] += o[c]["pred"] != p[c]["pred"]
rng = np.random.default_rng(0)
def contrast(x, y, idx=None):
    d = (x - y) if idx is None else (x - y)[idx]; n = len(d); obs = d.mean()
    boots = np.sort(rng.choice(d, (20000, n)).mean(1)); signs = rng.choice([-1, 1], (20000, n)); p = ((np.abs((signs * d).mean(1)) >= abs(obs) - 1e-12).sum() + 1) / 20001
    return {"n": n, "diff_pp": 100 * obs, "ci95_pp": [100 * boots[500], 100 * boots[19500]], "p_signflip": float(p), "up": int((d > 0).sum()), "down": int((d < 0).sum())}
P = [("C", "C_dir"), ("C", "C_vid"), ("C", "E_norm"), ("D90", "E_D90")]
prim = {f"{h}-{e}": contrast(acc[h], acc[e]) for h, e in P}
order = sorted(prim, key=lambda k: prim[k]["p_signflip"]); run = 0
for i, k in enumerate(order): run = max(run, min(1, (4 - i) * prim[k]["p_signflip"])); prim[k]["p_holm4"] = run
out = {"n_dev": len(Rd), "n_test": len(Rt), "dev_sha256": hashlib.sha256(a.dev.read_bytes()).hexdigest(), "test_sha256": hashlib.sha256(a.test.read_bytes()).hexdigest(),
       "accuracy": {c: 100 * float(acc[c].mean()) for c in conds}, "answers_changed_pct": chg, "primary": prim,
       "enorm_scale_median_of_medians": float(np.median(sc)), "enorm_scale_p10_p90": [float(np.percentile(sc, 10)), float(np.percentile(sc, 90))],
       "parity_vs_stage2": {"orders": tot, "mismatch_C": int(mis["C"]), "mismatch_base": int(mis["base"])},
       "vs_base": {c: contrast(acc[c], acc["base"]) for c in conds[1:]},
       "by_part_primary": {nm: {f"{h}-{e}": contrast(acc[h], acc[e], part == i) for h, e in P} for i, nm in enumerate(["dev", "test"])},
       "per_task_accuracy": {t: {c: 100 * float(acc[c][task == t].mean()) for c in conds} for t in sorted(set(task))}}
with a.out.open("x") as f: json.dump(out, f, indent=1)
print({c: round(v, 2) for c, v in out["accuracy"].items()}); print("changed", {c: round(v, 1) for c, v in chg.items()})
print("enorm scale", out["enorm_scale_median_of_medians"], out["enorm_scale_p10_p90"], "parity", out["parity_vs_stage2"])
for k, v in prim.items(): print("PRIMARY", k, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], "p", round(v["p_signflip"], 4), "holm", round(v["p_holm4"], 4), v["up"], v["down"])
for c, v in out["vs_base"].items(): print("vs base", c, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], round(v["p_signflip"], 4))
for nm in ["dev", "test"]: print(nm, {k: round(v["diff_pp"], 2) for k, v in out["by_part_primary"][nm].items()})
for t, v in out["per_task_accuracy"].items(): print(t, {c: round(x, 1) for c, x in v.items()})
