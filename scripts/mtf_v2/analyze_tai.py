"""Stage-1 analysis (protocol 2026-12-11_stage1_tai_protocol.md). Order-balanced accuracy, video = unit.
--select: from a dev run, print the chosen beta (highest accuracy; tie -> smaller beta). Otherwise full summary to --out."""
import argparse, hashlib, json, random
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--run", type=Path, required=True); ap.add_argument("--out", type=Path); ap.add_argument("--select", action="store_true"); a = ap.parse_args()
lines = a.run.read_text().splitlines(); meta = json.loads(lines[0])["meta"]; R = [json.loads(x) for x in lines[1:]]
assert len({(r["task"], r["video"]) for r in R}) == len(R) == len(meta["cohort"])
conds = ["base"] + [f"beta{b:g}" for b in meta["betas"]] + (["random"] if meta["random_beta"] else [])
acc = {c: [sum(o[c]["pred"] == o["gold"] for o in r["orders"]) / len(r["orders"]) for r in R] for c in conds}
mean = lambda x: 100 * sum(x) / len(x)
if a.select:
    best = max(meta["betas"], key=lambda b: (mean(acc[f"beta{b:g}"]), -b)); print(f"{best:g}"); raise SystemExit
def contrast(x, y, n_boot=20000, seed=0):
    d = [i - j for i, j in zip(x, y)]; n = len(d); rr = random.Random(seed); obs = sum(d) / n
    boots = sorted(sum(rr.choices(d, k=n)) / n for _ in range(n_boot))
    ge = sum(abs(sum(v if rr.random() < .5 else -v for v in d) / n) >= abs(obs) - 1e-12 for _ in range(n_boot))
    return {"n": n, "diff_pp": 100 * obs, "ci95_pp": [100 * boots[int(.025 * n_boot)], 100 * boots[int(.975 * n_boot)]], "p_signflip": (ge + 1) / (n_boot + 1),
            "videos_up": sum(v > 0 for v in d), "videos_down": sum(v < 0 for v in d)}
tasks = sorted({r["task"] for r in R})
out = {"run_sha256": hashlib.sha256(a.run.read_bytes()).hexdigest(), "part": meta["part"], "l_src": meta["l_src"], "n": len(R),
       "accuracy": {c: mean(acc[c]) for c in conds},
       "per_task": {t: {c: mean([v for v, r in zip(acc[c], R) if r["task"] == t]) for c in conds} for t in tasks},
       "answers_changed_pct": {c: mean([sum(o[c]["pred"] != o["base"]["pred"] for o in r["orders"]) / len(r["orders"]) for r in R]) for c in conds[1:]},
       "vs_base": {c: contrast(acc[c], acc["base"]) for c in conds[1:]}}
if meta["random_beta"]:
    out["tai_vs_random"] = contrast(acc[f"beta{meta['random_beta']:g}"], acc["random"])
with a.out.open("x") as f: json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
