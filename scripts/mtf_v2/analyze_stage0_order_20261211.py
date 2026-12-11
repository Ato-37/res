"""Prespecified analysis of experiments/2026-12-11_stage0_protocol.md (written before any changed-order output exists).
Usage: analyze_stage0_order_20261211.py --run RUN.jsonl --out NEW.json [--partial]"""
import argparse, hashlib, json, math, os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_headsets_sources_20261211 import SOURCES, load_sources, agree_new
ap = argparse.ArgumentParser(); ap.add_argument("--run", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--partial", action="store_true")
ap.add_argument("--outputs", default=os.path.expanduser("~/external/mtf_v2/outputs")); a = ap.parse_args()
TASKS = ("Action Antonym", "Scene Transition", "Action Sequence", "Object Count")
existing, source_sha = load_sources(a.outputs)
lines = a.run.read_text().splitlines(); meta = json.loads(lines[0])["meta"]; assert meta["source_sha256"] == source_sha and meta["order"] == "changed"
new = {}
for line in lines[1:]:
    r = json.loads(line); assert (r["task"], r["video"]) not in new; new[(r["task"], r["video"])] = r
if not a.partial: assert len(new) == sum(len(existing[t]) for t in TASKS), len(new)
def binom_sf(k, n): return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0
def holm(p):
    out, run = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1.0, (len(p) - i) * p[k])); out[k] = run
    return out
res = {"run_sha256": hashlib.sha256(a.run.read_bytes()).hexdigest(), "tasks": {}}
for t in TASKS:
    fmt = SOURCES[t][0]; R = [new[(t, v)] for v in existing[t] if (t, v) in new]
    if not R: continue
    n = len(R); V = {k: [agree_new(fmt, r, k) for r in R] for k in R[0]["cells"]}
    rand = [sum(V[f"restore_lm{i}"][j] for i in range(10)) / 10 for j in range(n)]
    b = sum(x and not y for x, y in zip(V["restore_top10"], V["restore_attn"])); c = sum(y and not x for x, y in zip(V["restore_top10"], V["restore_attn"]))
    d = (b - c) / n; se = math.sqrt(max((b + c) - (b - c) ** 2 / n, 0)) / n
    dr = [x - y for x, y in zip(V["restore_top10"], rand)]; mr = sum(dr) / n; ser = math.sqrt(sum((x - mr) ** 2 for x in dr) / max(n - 1, 1) / n)
    right = lambda r, k=None: (r["normal"] if k is None else r["cells"][k])["m"] > 0
    flips = {k: {"x_to_o": sum((not right(r)) and right(r, k) for r in R), "o_to_x": sum(right(r) and not right(r, k) for r in R)} for k in ("block_top10", "block_attn", "block_lm0")}
    res["tasks"][t] = {"n": n, "accuracy_normal_changed_order": 100 * sum(right(r) for r in R) / n,
        "agree_pct": {**{k: 100 * sum(V[k]) / n for k in ("full", "restore_top10", "restore_attn")}, "random_mean": 100 * sum(rand) / n},
        "changed_pct_block_only": {k: 100 - 100 * sum(V[k]) / n for k in ("block_top10", "block_attn", "block_lm0", "block_lm1", "block_lm2")},
        "top10_minus_attn": {"diff_pp": 100 * d, "ci95_pp": [100 * (d - 1.96 * se), 100 * (d + 1.96 * se)], "p_one_sided_mcnemar": binom_sf(b, b + c)},
        "top10_minus_random": {"diff_pp": 100 * mr, "ci95_pp": [100 * (mr - 1.96 * ser), 100 * (mr + 1.96 * ser)]}, "flips": flips}
T = res["tasks"]; res["holm_top10_vs_attn"] = holm({t: T[t]["top10_minus_attn"]["p_one_sided_mcnemar"] for t in T})
res["pass_by_task"] = {t: res["holm_top10_vs_attn"][t] < 0.05 and T[t]["top10_minus_attn"]["ci95_pp"][0] > 0 and T[t]["top10_minus_random"]["ci95_pp"][0] > 0 for t in T}
with a.out.open("x") as f: json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
