"""Same-layer random-head control (protocol experiments/2026-12-20_samelayer_protocol.md). 841 videos (2-option tasks), pooled dev+test, video = unit.
Primary (Holm 2): L1 - Rbar (Rbar = per-video mean of R1,R2,R3 accuracies), Rbar - A."""
import json, hashlib, sys
import numpy as np
from pathlib import Path
H = Path.home(); D5 = H / "external/mtf_v2/outputs/stage5_samelayer_20261220"; D4 = H / "external/mtf_v2/outputs/stage4_layers_20261220"
def rd(d):
    R = {}
    for p in ("dev.jsonl", "test.jsonl"):
        for x in (d / p).read_text().splitlines()[1:]:
            r = json.loads(x); R[(r["task"], r["video"])] = r
    return R
for p in ("dev.jsonl", "test.jsonl"):
    m = json.loads((D5 / p).read_text().splitlines()[0])["meta"]; assert m["sets_sha256"] == hashlib.sha256((D5 / "sets_samelayer.json").read_bytes()).hexdigest() and m["beta"] == 1.0
R5, R4 = rd(D5), rd(D4); keys = sorted(R5); assert len(keys) == 841 and all(k in R4 for k in keys)
mb = ml = tot = 0
for k in keys:
    assert len(R5[k]["orders"]) == len(R4[k]["orders"])
    for o, p in zip(R5[k]["orders"], R4[k]["orders"]): tot += 1; mb += o["base"]["pred"] != p["base"]["pred"]; ml += o["L1"]["pred"] != p["L1"]["pred"]
acc = lambda r, c: np.mean([o[c]["pred"] == o["gold"] for o in r["orders"]])
V = {c: np.array([acc(R5[k], c) for k in keys]) for c in ["base", "L1", "R1", "R2", "R3"]}; V["Rbar"] = (V["R1"] + V["R2"] + V["R3"]) / 3
chg = {c: float(100 * np.mean([np.mean([o[c]["pred"] != o["base"]["pred"] for o in R5[k]["orders"]]) for k in keys])) for c in ["L1", "R1", "R2", "R3"]}
sc = np.array([o["scale_" + r] for k in keys for o in R5[k]["orders"] for r in ("R1", "R2", "R3")]); task = np.array([k[0] for k in keys]); rng = np.random.default_rng(0)
def ct(d):
    n = len(d); b = np.sort(rng.choice(d, (20000, n)).mean(1)); s = rng.choice([-1, 1], (20000, n)); p = ((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / 20001
    return {"diff_pp": 100 * d.mean(), "ci95_pp": [100 * b[500], 100 * b[19500]], "p": float(p), "up": int((d > 0).sum()), "down": int((d < 0).sum())}
prim = {"L1-Rbar": ct(V["L1"] - V["Rbar"]), "Rbar-A": ct(V["Rbar"] - V["base"])}; order = sorted(prim, key=lambda k: prim[k]["p"]); run = 0
for i, k in enumerate(order): run = max(run, min(1, (2 - i) * prim[k]["p"])); prim[k]["holm2"] = run
out = {"n": len(keys), "orders": tot, "parity_base_mismatch_vs_stage4": int(mb), "parity_L1_mismatch_vs_stage4": int(ml), "accuracy": {c: 100 * float(v.mean()) for c, v in V.items()}, "answers_changed_pct": chg,
       "scale_median": float(np.median(sc)), "scale_p10_p90": [float(np.percentile(sc, 10)), float(np.percentile(sc, 90))], "primary": prim,
       "secondary": {**{f"{r}-A": ct(V[r] - V["base"]) for r in ("R1", "R2", "R3")}, **{f"L1-{r}": ct(V["L1"] - V[r]) for r in ("R1", "R2", "R3")}, "L1-A": ct(V["L1"] - V["base"])},
       "per_task": {t: {c: 100 * float(V[c][task == t].mean()) for c in ["base", "L1", "R1", "R2", "R3", "Rbar"]} for t in sorted(set(task))}}
json.dump(out, open(sys.argv[1], "x"), indent=1)
print({c: round(v, 2) for c, v in out["accuracy"].items()}, "parity base/L1 mismatch", mb, ml, "/", tot); print("changed", {c: round(v, 1) for c, v in chg.items()}, "scale", round(out["scale_median"], 1), [round(x, 1) for x in out["scale_p10_p90"]])
for k, v in prim.items(): print("PRIMARY", k, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], "p", round(v["p"], 4), "holm2", round(v["holm2"], 4), v["up"], v["down"])
for k, v in out["secondary"].items(): print("sec", k, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], round(v["p"], 4))
for t, v in out["per_task"].items(): print(t, {c: round(x, 1) for c, x in v.items()})
