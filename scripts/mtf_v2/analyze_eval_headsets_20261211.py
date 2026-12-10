"""Prespecified analysis (protocol 2026-12-10 + addendum 2026-12-11), written before any evaluation output exists.
Usage: analyze_eval_headsets_20261211.py --run RUN.jsonl --out NEW.json [--partial for smoke]"""
import argparse, hashlib, json, math, os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_headsets_sources_20261211 import SOURCES, TASKS, load_sources, agree_existing, agree_new

ap = argparse.ArgumentParser(); ap.add_argument("--run", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--partial", action="store_true")
ap.add_argument("--outputs", default=os.path.expanduser("~/external/mtf_v2/outputs")); a = ap.parse_args()
existing, source_sha = load_sources(a.outputs)
lines = a.run.read_text().splitlines()
meta = json.loads(lines[0])["meta"]; assert meta["source_sha256"] == source_sha
new = {}
for line in lines[1:]:
    r = json.loads(line); assert (r["task"], r["video"]) not in new; new[(r["task"], r["video"])] = r
if not a.partial: assert len(new) == sum(n for _, _, n in SOURCES.values()), len(new)

def binom_sf(k, n):  # P(X >= k), X ~ Bin(n, 1/2)
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0
def holm(p):
    order = sorted(p, key=p.get); out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[k])); out[k] = running
    return out
def paired(x, y):  # x - y
    n = len(x); b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y))
    d = (b - c) / n; se = math.sqrt(max((b + c) - (b - c) ** 2 / n, 0)) / n
    return {"n": n, "diff_pp": 100 * d, "x_only": b, "y_only": c, "ci95_pp": [100 * (d - 1.96 * se), 100 * (d + 1.96 * se)], "se": se}

res = {"run_sha256": hashlib.sha256(a.run.read_bytes()).hexdigest(), "tasks": {}}
for t in TASKS:
    fmt = SOURCES[t][0]; vids = [v for v in existing[t] if (t, v) in new]
    if not vids: continue
    old10 = [agree_existing(fmt, existing[t][v], "restore_top10") for v in vids]
    V = {k: [agree_new(fmt, new[(t, v)], k) for v in vids] for k in new[(t, vids[0])]["cells"]}
    res["tasks"][t] = {"n": len(vids),
        "pct": {"aa10_existing": 100 * sum(old10) / len(vids), **{k: 100 * sum(V[k]) / len(vids) for k in ("full", "restore_aa10", "restore_aa10p", "restore_aa10g")},
                "random_mean": 100 * sum(sum(V[f"restore_lm{i}"]) for i in range(10)) / (10 * len(vids))},
        "reproduction_aa10_disagreements": sum(i != j for i, j in zip(old10, V["restore_aa10"])),
        "aa10p_minus_aa10": paired(V["restore_aa10p"], old10), "aa10g_minus_aa10p": paired(V["restore_aa10g"], V["restore_aa10p"])}
T = res["tasks"]
if "Moving Direction" in T:
    c = T["Moving Direction"]["aa10p_minus_aa10"]; p = binom_sf(c["x_only"], c["x_only"] + c["y_only"])
    res["primary"] = {"task": "Moving Direction", "p_one_sided_exact_mcnemar": p, "diff_pp": c["diff_pp"], "supported": p < 0.05 and c["diff_pp"] >= 5}
ni = {}
for t in ("Scene Transition", "Action Sequence", "Object Count"):  # non-inferiority, margin 5 pp, one-sided paired z
    if t not in T: continue
    c = T[t]["aa10p_minus_aa10"]; z = c["diff_pp"] / 100 + 0.05
    ni[t] = 0.5 * math.erfc(z / c["se"] / math.sqrt(2)) if c["se"] > 0 else (0.0 if z > 0 else 1.0)
res["secondary_noninferiority_holm"] = holm(ni)
gp = {}
for t in ("Moving Direction", "Scene Transition", "Action Sequence", "Object Count"):
    if t not in T: continue
    c = T[t]["aa10g_minus_aa10p"]; m = c["x_only"] + c["y_only"]
    gp[t] = min(1.0, 2 * binom_sf(max(c["x_only"], c["y_only"]), m)) if m else 1.0
res["secondary_greedy_vs_aa10p_holm"] = holm(gp)
with a.out.open("x") as f: json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
