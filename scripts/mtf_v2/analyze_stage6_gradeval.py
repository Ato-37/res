"""Gradient-search evaluation (amended protocol, experiments/2026-12-21_grad_search_protocol.md). 613 videos (dev second half + test), 2-option tasks, video = unit.
Primary (Holm 3): G30 - C, G30 - RG30, G10 - C. Secondary: G30-A, G10-A, C-A, G30-G10, C-RG30, parts, tasks."""
import json, hashlib, sys
import numpy as np
from pathlib import Path
H = Path.home(); D = H / "external/mtf_v2/outputs/stage6_gradsearch_20261221"; D2 = H / "external/mtf_v2/outputs/stage2_heads_20261217"
L = (D / "eval.jsonl").read_text().splitlines(); meta = json.loads(L[0])["meta"]; R = [json.loads(x) for x in L[1:]]
assert meta["sets_sha256"] == hashlib.sha256((D / "sets_grad.json").read_bytes()).hexdigest() and meta["beta"] == 1.0
coh = json.load(open(D / "eval_cohort.json")); assert len(R) == len(coh) == 613 and [[r["task"], r["video"]] for r in R] == [list(x) for x in coh] or {(r["task"], r["video"]) for r in R} == {tuple(x) for x in coh}
S2 = {}
for p in ("dev.jsonl", "test.jsonl"):
    for x in (D2 / p).read_text().splitlines()[1:]:
        r = json.loads(x); S2[(r["task"], r["video"])] = r
mis_b = mis_c = tot = 0
for r in R:
    q = S2[(r["task"], r["video"])]; assert len(q["orders"]) == len(r["orders"])
    for o, p in zip(r["orders"], q["orders"]): tot += 1; mis_b += o["base"]["pred"] != p["base"]["pred"]; mis_c += o["C"]["pred"] != p["C"]["pred"]
acc = lambda r, c: np.mean([o[c]["pred"] == o["gold"] for o in r["orders"]])
conds = ["base", "C", "G10", "G30", "RG30"]; V = {c: np.array([acc(r, c) for r in R]) for c in conds}
chg = {c: float(100 * np.mean([np.mean([o[c]["pred"] != o["base"]["pred"] for o in r["orders"]]) for r in R])) for c in conds[1:]}
sc = np.array([o["scale_RG30"] for r in R for o in r["orders"]]); task = np.array([r["task"] for r in R])
test_keys = set(); sp = json.load(open(H / "external/mtf_v2/splits/tvbench_split_v1.json"))
for t, v in sp["tasks"].items(): test_keys |= {(t, x) for x in v["test"]}
is_test = np.array([(r["task"], r["video"]) in test_keys for r in R]); rng = np.random.default_rng(0)
def ct(d):
    n = len(d); b = np.sort(rng.choice(d, (20000, n)).mean(1)); s = rng.choice([-1, 1], (20000, n)); p = ((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / 20001
    return {"diff_pp": 100 * d.mean(), "ci95_pp": [100 * b[500], 100 * b[19500]], "p": float(p), "up": int((d > 0).sum()), "down": int((d < 0).sum())}
P = {"G30-C": V["G30"] - V["C"], "G30-RG30": V["G30"] - V["RG30"], "G10-C": V["G10"] - V["C"]}
prim = {k: ct(d) for k, d in P.items()}; order = sorted(prim, key=lambda k: prim[k]["p"]); run = 0
for i, k in enumerate(order): run = max(run, min(1, (3 - i) * prim[k]["p"])); prim[k]["holm3"] = run
sets = json.load(open(D / "sets_grad.json"))
out = {"n": len(R), "n_dev_second_half": int((~is_test).sum()), "n_test": int(is_test.sum()), "orders": tot, "parity_base_mismatch_vs_stage2": int(mis_b), "parity_C_mismatch_vs_stage2": int(mis_c),
       "accuracy": {c: 100 * float(v.mean()) for c, v in V.items()}, "answers_changed_pct": chg, "scale_RG30_median": float(np.median(sc)), "scale_p10_p90": [float(np.percentile(sc, 10)), float(np.percentile(sc, 90))],
       "primary": prim, "secondary": {k: ct(a - b) for k, (a, b) in {"G30-A": (V["G30"], V["base"]), "G10-A": (V["G10"], V["base"]), "C-A": (V["C"], V["base"]), "G30-G10": (V["G30"], V["G10"]), "C-RG30": (V["C"], V["RG30"]), "RG30-A": (V["RG30"], V["base"])}.items()},
       "by_part": {nm: {k: ct(d[m]) for k, d in P.items()} for nm, m in (("dev_second_half", ~is_test), ("test", is_test))},
       "per_task": {t: {c: 100 * float(V[c][task == t].mean()) for c in conds} for t in sorted(set(task))},
       "sets": {"overlap_G10_C": sets["overlap_G10_C"], "overlap_G30_C": sets.get("overlap_G30_C"), "layers_G10": sets["layers_G10"], "layers_G30": sets.get("layers_G30")}}
json.dump(out, open(sys.argv[1], "x"), indent=1)
print({c: round(v, 2) for c, v in out["accuracy"].items()}, "parity base/C mismatch", mis_b, mis_c, "/", tot); print("changed", {c: round(v, 1) for c, v in chg.items()}, "scale", round(out["scale_RG30_median"], 1))
for k, v in prim.items(): print("PRIMARY", k, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], "p", round(v["p"], 4), "holm3", round(v["holm3"], 4), v["up"], v["down"])
for k, v in out["secondary"].items(): print("sec", k, round(v["diff_pp"], 2), [round(x, 2) for x in v["ci95_pp"]], round(v["p"], 4))
for nm, d in out["by_part"].items(): print(nm, {k: round(v["diff_pp"], 2) for k, v in d.items()})
for t, v in out["per_task"].items(): print(t, {c: round(x, 1) for c, x in v.items()})
print("sets", out["sets"])
