"""Stage-2 ranking per experiments/2026-12-10_aa_full_selection_protocol.md: AA10' = top 10 of the 40 candidates on the 156 re-scoring videos only.
Descriptive: overlap with AA10, split-half rank correlation (fixed seed, 1000 splits), score tail. Usage: --stage2 JSONL --out NEW.json"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--stage2", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
R = [json.loads(x) for x in a.stage2.read_text().splitlines()[1:] if x.strip()]
vids = sorted({r["video"] for r in R}); heads = sorted({(r["layer"], r["head"]) for r in R})
assert len(R) == len(vids) * len(heads) == 156 * 40
M = np.full((len(vids), len(heads)), np.nan); vi = {v: i for i, v in enumerate(vids)}; hi = {h: i for i, h in enumerate(heads)}
for r in R: M[vi[r["video"]], hi[(r["layer"], r["head"])]] = (r["d"] - r["d_full"]) * np.sign(r["base_margin"])
assert not np.isnan(M).any()
sc = M.mean(0); order = np.argsort(-sc)
AA10 = [(20,28),(19,4),(18,9),(17,13),(18,30),(15,5),(18,10),(16,3),(20,10),(16,30)]
new = [heads[i] for i in order[:10]]
rank = lambda x: np.argsort(np.argsort(x))
rng = np.random.RandomState(20261210); rho = []; ov = []
for _ in range(1000):
    p = rng.permutation(len(vids)); s1, s2 = M[p[:78]].mean(0), M[p[78:]].mean(0)
    rho.append(np.corrcoef(rank(s1), rank(s2))[0, 1]); ov.append(len(set(np.argsort(-s1)[:10]) & set(np.argsort(-s2)[:10])))
res = {"input_sha256": hashlib.sha256(a.stage2.read_bytes()).hexdigest(), "n_videos": len(vids), "n_candidates": len(heads),
       "AA10_new": [list(h) for h in new], "scores_top15": [[list(heads[i]), float(sc[i])] for i in order[:15]],
       "overlap_with_AA10": len(set(new) & set(AA10)), "only_new": [list(h) for h in new if h not in AA10], "only_old": [list(h) for h in AA10 if h not in new],
       "AA10_ranks_in_stage2": {f"{l},{h}": (int(np.where(order == hi[(l, h)])[0][0]) + 1 if (l, h) in hi else None) for l, h in AA10},
       "split_half_spearman_mean": float(np.mean(rho)), "split_half_top10_overlap_mean": float(np.mean(ov))}
with open(a.out, "x") as f: json.dump(res, f, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "input_sha256"}))
