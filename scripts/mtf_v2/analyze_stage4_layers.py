"""Layer-split analysis (protocol experiments/2026-12-20_layer_split_protocol.md). 2-option tasks, pooled dev+test, video = unit.
Primary (Holm 6): G1,G2,G3 - A ; C - L1,L2,L3. A and C from stage 2 outputs (A also recomputed here: parity count)."""
import json, hashlib, sys
import numpy as np
from pathlib import Path
H = Path.home(); D4 = H / "external/mtf_v2/outputs/stage4_layers_20261220"; D2 = H / "external/mtf_v2/outputs/stage2_heads_20261217"
def load(d):
    R = {}
    for p in ("dev.jsonl", "test.jsonl"):
        L = (d / p).read_text().splitlines(); m = json.loads(L[0])["meta"]
        for x in L[1:]:
            r = json.loads(x); R[(r["task"], r["video"])] = r
        yield m
    return R
def rd(d):
    R = {}
    for p in ("dev.jsonl", "test.jsonl"):
        for x in (d / p).read_text().splitlines()[1:]:
            r = json.loads(x); R[(r["task"], r["video"])] = r
    return R
m4 = [json.loads((D4 / p).read_text().splitlines()[0])["meta"] for p in ("dev.jsonl", "test.jsonl")]
assert all(m["sets_sha256"] == hashlib.sha256((D4 / "sets_layers.json").read_bytes()).hexdigest() and m["beta"] == 1.0 for m in m4)
R4, R2 = rd(D4), rd(D2); keys = sorted(R4); assert len(keys) == 841 and all(k in R2 for k in keys)
mis = tot = 0
for k in keys:
    assert len(R4[k]["orders"]) == len(R2[k]["orders"])
    for o, p in zip(R4[k]["orders"], R2[k]["orders"]): tot += 1; mis += o["base"]["pred"] != p["base"]["pred"]
acc = lambda r, c: np.mean([o[c]["pred"] == o["gold"] for o in r["orders"]])
V = {c: np.array([acc(R4[k], c) for k in keys]) for c in ["base", "G1", "G2", "G3", "L1", "L2", "L3"]}; V["C"] = np.array([acc(R2[k], "C") for k in keys]); V["A2"] = np.array([acc(R2[k], "base") for k in keys])
chg = {c: float(100 * np.mean([np.mean([o[c]["pred"] != o["base"]["pred"] for o in R4[k]["orders"]]) for k in keys])) for c in ["G1", "G2", "G3", "L1", "L2", "L3"]}
part = np.array([0 if (k in {kk for kk in keys}) and False else 0 for k in keys]); task = np.array([k[0] for k in keys])
rng = np.random.default_rng(0)
def ct(d):
    n = len(d); b = np.sort(rng.choice(d, (20000, n)).mean(1)); s = rng.choice([-1, 1], (20000, n)); p = ((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / 20001
    return {"diff_pp": 100 * d.mean(), "ci95_pp": [100 * b[500], 100 * b[19500]], "p": float(p), "up": int((d > 0).sum()), "down": int((d < 0).sum())}
P = {"G1-A": V["G1"] - V["base"], "G2-A": V["G2"] - V["base"], "G3-A": V["G3"] - V["base"], "C-L1": V["C"] - V["L1"], "C-L2": V["C"] - V["L2"], "C-L3": V["C"] - V["L3"]}
prim = {k: ct(d) for k, d in P.items()}; order = sorted(prim, key=lambda k: prim[k]["p"]); run = 0
for i, k in enumerate(order): run = max(run, min(1, (6 - i) * prim[k]["p"])); prim[k]["holm6"] = run
out = {"n": len(keys), "orders": tot, "parity_base_mismatch": int(mis), "accuracy": {c: 100 * float(v.mean()) for c, v in V.items()}, "answers_changed_pct": chg, "primary": prim,
       "C-A": ct(V["C"] - V["base"]), "sum_G_minus_A_pp": 100 * float((V["G1"] + V["G2"] + V["G3"] - 3 * V["base"]).mean()),
       "per_task": {t: {c: 100 * float(V[c][task == t].mean()) for c in ["base", "C", "G1", "G2", "G3", "L1", "L2", "L3"]} for t in sorted(set(task))}}
json.dump(out, open(sys.argv[1], "x"), indent=1)
print({c: round(v, 2) for c, v in out["accuracy"].items()}, "parity mismatch", mis, "/", tot); print("changed", {c: round(v, 1) for c, v in chg.items()})
for k, v in prim.items(): print("PRIMARY", k, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], "p", round(v["p"], 4), "holm6", round(v["holm6"], 4), v["up"], v["down"])
print("C-A", round(out["C-A"]["diff_pp"], 2), "sum(G-A)", round(out["sum_G_minus_A_pp"], 2))
for t, v in out["per_task"].items(): print(t, {c: round(x, 1) for c, x in v.items()})
