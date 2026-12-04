#!/usr/bin/env python3
"""Freeze the attention-high control heads for each path (outcome-free).

For every layer holding selected top-10 heads, take the same number of NON-top-10 heads with the largest mean attention
mass along the path, measured on the stored dev attention files (AA, 156 videos, not used to select the top 10).
q2l: attention from the last position to the question tokens (stem, option letters, options, other_q).
v2q: mean attention from the question positions to the video tokens (frame0..7).
Plan: experiments/2026-12-05_attention_control_plan.md
"""
import hashlib, json, os
from collections import Counter

OUT = os.path.expanduser("~/external/mtf_v2/outputs")
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
Q = ("stem", "letter0", "option0", "letter1", "option1", "other_q")
result = {}
for path in ("q2l", "v2q"):
    source = f"{OUT}/hc_attn_AA_{path}_20261130.jsonl"
    rows = [json.loads(line) for line in open(source)]
    meta, body = rows[0]["meta"], rows[1:]
    (key, info), = json.load(open(f"{OUT}/loo_select_AA_{path}_20261129.json")).items()
    top = [tuple(h) for h in info["top"]]
    assert top == [tuple(h) for h in meta["top"]] and len(body) == 156 and len({r["video"] for r in body}) == 156
    segments = Q if path == "q2l" else tuple(f"frame{i}" for i in range(8))
    mass = {tuple(map(int, k.split(","))): sum(sum(r["heads"][k].get(s, 0) for s in segments) for r in body) / len(body)
            for k in body[0]["heads"]}
    control = []
    for layer, count in sorted(Counter(l for l, _ in top).items()):
        pool = sorted((h for h in mass if h[0] == layer and h not in top), key=lambda h: (-mass[h], h[1]))
        control += pool[:count]
    assert len(control) == len(top) and not set(control) & set(top)
    result[path] = {"pair": key, "top": top, "control": control, "segments": segments, "n_attention_videos": len(body),
                    "top_mean_mass": sum(mass[h] for h in top) / len(top),
                    "control_mean_mass": sum(mass[h] for h in control) / len(control),
                    "attention_sha256": hashlib.sha256(open(source, "rb").read()).hexdigest()}
with open(f"{REPO}/results/mtf_attention_control_sets_20261205.json", "x") as f:
    json.dump(result, f, indent=1)
for path, v in result.items():
    print(path, "top mass %.3f control mass %.3f" % (v["top_mean_mass"], v["control_mean_mass"]), v["control"])
