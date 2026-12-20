"""Gradient head search analysis (protocol experiments/2026-12-21_grad_search_protocol.md).
validate: parity of the cached single-token path + Spearman(mean g, mean exact e) and top-30 precision -> gate. search: freeze G10/G30 and a layer-matched random set, write sets + eval cohort."""
import argparse, json, random, hashlib
import numpy as np
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["validate", "search"], required=True); ap.add_argument("--run", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--sets_c", type=Path); ap.add_argument("--split", type=Path); a = ap.parse_args()
L = a.run.read_text().splitlines(); meta = json.loads(L[0])["meta"]; R = [json.loads(x) for x in L[1:]]; O = [o for r in R for o in r["orders"]]
rank = lambda v: np.argsort(np.argsort(v)).astype(float)
if a.mode == "validate":
    G = np.mean([o["g"] for o in O], 0); E = np.mean([o["e"] for o in O], 0); assert len(E) == 1024
    rho = float(np.corrcoef(rank(G), rank(E))[0, 1]); top = np.argsort(-G)[:30]; prec = float((E[top] > 0).mean()); pear = float(np.corrcoef(G, E)[0, 1]); ov = len(set(top) & set(np.argsort(-E)[:30]))
    out = {"n_videos": len(R), "n_orders": len(O), "max_logit_diff_cache_vs_full": float(max(o["logit_maxdiff"] for o in O)), "max_margin_diff": float(max(abs(o["m_full"] - o["m_cache"]) for o in O)),
           "spearman_g_vs_e": rho, "top30_precision_e_positive": prec, "top30_mean_e": float(E[top].mean()), "all_mean_e": float(E.mean()),
           "gate_pass_original": bool(rho >= 0.5 and prec >= 0.6), "pearson_g_vs_e": pear, "top30_overlap_with_exact_top30": int(ov),
           "gate_pass_amended": bool(pear >= 0.9 and ov >= 20 and prec >= 0.6)}
    json.dump(out, open(a.out, "x"), indent=1); print(out); raise SystemExit(0 if out["gate_pass_amended"] else 3)
G = np.mean([o["g"] for o in O], 0).reshape(32, 32); order = sorted(((l, h) for l in range(32) for h in range(32)), key=lambda p: (-G[p], p))
G10, G30 = order[:10], order[:30]; C = [tuple(x) for x in json.load(open(a.sets_c))["sets"]["C"]]
rr = random.Random(301); need = {}
for l, _ in G30: need[l] = need.get(l, 0) + 1
used = set(G30) | set(C); RG = []
for l in sorted(need):
    free = [h for h in range(32) if (l, h) not in used]; ch = rr.sample(free, need[l]); RG += [(l, h) for h in ch]
assert len(RG) == 30 and sorted(l for l, _ in RG) == sorted(l for l, _ in G30)
sets = {"C": [list(x) for x in C], "G10": [list(x) for x in G10], "G30": [list(x) for x in G30], "RG30": [list(x) for x in RG]}
split = json.load(open(a.split)); T = ["Action Antonym", "Action Sequence", "Scene Transition"]
cohort = [[t, v] for t in T for v in split["tasks"][t]["dev"][len(split["tasks"][t]["dev"]) // 2:]] + [[t, v] for t in T for v in split["tasks"][t]["test"]]
used_search = {(r["task"], r["video"]) for r in R}; assert not used_search & {tuple(x) for x in cohort}
json.dump({"sets": sets, "n_search_videos": len(R), "n_search_orders": len(O), "overlap_G10_C": len(set(G10) & set(C)), "overlap_G30_C": len(set(G30) & set(C)), "layers_G30": sorted(l for l, _ in G30), "layers_G10": sorted(l for l, _ in G10), "score_top10": [float(G[p]) for p in G10]}, open(a.out, "x"))
json.dump(cohort, open(a.out.with_name("eval_cohort.json"), "x")); print({k: len(v) for k, v in sets.items()}, "eval videos", len(cohort), "G10", G10, "overlap with C", len(set(G10) & set(C)))
