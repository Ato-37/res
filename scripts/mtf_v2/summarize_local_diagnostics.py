"""Produce privacy-safe paired summaries for local Map-the-Flow runs."""
import argparse
import hashlib
import json
import math
from itertools import combinations
import random
import statistics as st
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("input", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
raw = args.input.read_bytes()
header, *rows = map(json.loads, raw.splitlines())
meta = header["meta"]
assert len(rows) == meta["n"] and len({r["video_number"] for r in rows}) == len(rows)
if "orders" in meta:
    assert all(set(r["orders"]) == set(meta["orders"]) for r in rows)
    assert all(set(o) == set(meta["conditions"]) for r in rows for o in r["orders"].values())
else:
    assert all(set(r["conditions"]) == set(meta["conditions"]) for r in rows)
    assert all(len(r["conditions"][k]) == meta["reps"] for r in rows for k in meta["conditions"])

def interval(values):
    rng = random.Random(0)
    simulated = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return {"mean":st.mean(values), "bootstrap_ci95":[simulated[249], simulated[9749]]}

summary = {"metadata":meta,"output_sha256":hashlib.sha256(raw).hexdigest(),"n_effective":len(rows),"failures":0}
if "orders" in meta:
    pairs = list(combinations(range(4), 2))
    def oriented(m,k):
        return ((m["standard"] > 0)-(m["standard"] < 0))*m[k]
    def interaction(m,i,j):
        return oriented(m,f"pair{i}{j}")-oriented(m,f"single{i}")-oriented(m,f"single{j}")+oriented(m,"full")
    summary["primary"] = interval([st.mean(interaction(m,i,j) for m in r["orders"].values() for i,j in pairs) for r in rows])
    summary["full_vs_standard"] = interval([st.mean(oriented(m,"full")-oriented(m,"standard") for m in r["orders"].values()) for r in rows])
    summary["pair_mean_descriptive"] = {f"pair{i}{j}":st.mean(interaction(m,i,j) for r in rows for m in r["orders"].values()) for i,j in pairs}
    summary["single_mean_descriptive"] = {f"single{i}":st.mean(oriented(m,f"single{i}")-oriented(m,"full") for r in rows for m in r["orders"].values()) for i in range(4)}
    summary["baseline_ties"] = sum(m["standard"] == 0 for r in rows for m in r["orders"].values())
elif "noop_mask" in meta["conditions"]:
    timings = {k:[st.median(x["seconds"] for x in r["conditions"][k]) for r in rows] for k in meta["conditions"]}
    summary["conditions"] = {
        k:{"video_median_seconds":st.median(timings[k]),
           "vs_standard_seconds":interval([a-b for a,b in zip(timings[k],timings["standard"])]),
           "peak_allocated_mib":max(x["peak_allocated_mib"] for r in rows for x in r["conditions"][k]),
           "peak_reserved_mib":max(x["peak_reserved_mib"] for r in rows for x in r["conditions"][k]),
           "correct":sum(r["conditions"][k][0]["answer"]==r["gold"] for r in rows),
           "changed":sum(r["conditions"][k][0]["answer"]!=r["conditions"]["standard"][0]["answer"] for r in rows)}
        for k in timings}
    summary["restore5_minus_restore10_seconds"] = interval([a-b for a,b in zip(timings["restore5_m1"],timings["restore10"])])
    summary["noop_max_abs_margin_error"] = max(abs(a["margin"]-b["margin"]) for r in rows for a,b in zip(r["conditions"]["standard"],r["conditions"]["noop_mask"]))
else:
    margins = [{k:r["conditions"][k][0]["margin"] for k in meta["conditions"]} for r in rows]
    def confidence_score(m,k):
        return math.copysign(1,m["standard"])*m[k]
    summary["primary"] = interval([sum(sign*confidence_score(m,k) for sign,k in [(1,"question"),(-1,"joint"),(-1,"standard"),(1,"direct")]) for m in margins])
    summary["conditions"] = { k: {
        "confidence_change":interval([confidence_score(m,k)-abs(m["standard"]) for m in margins]),
        "mean_abs_margin_change":st.mean(abs(m[k]-m["standard"]) for m in margins),
        "changed":sum(r["conditions"][k][0]["answer"]!=r["conditions"]["standard"][0]["answer"] for r in rows)
        } for k in meta["conditions"] }
with args.output.open("x") as out:
    json.dump(summary,out,indent=2)
    out.write("\n")
print(json.dumps(summary,ensure_ascii=False))
