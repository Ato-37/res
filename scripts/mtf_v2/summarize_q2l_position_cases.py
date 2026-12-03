"""Analyze the four prompt variants at the video unit, without publishing row identifiers."""
import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("input", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
raw = args.input.read_bytes()
header, *records = map(json.loads, raw.splitlines())
assert len(records) == header["meta"]["n_per_task"]
assert len({record["video"] for record in records}) == len(records)
arms = ("none", "q2l_full", "q2l_block10", "q2l_restore10")
keys = ("oo", "so", "os", "ss")
video_diffs, video_scores = [], []
rates = {arm:{key:0 for key in keys} for arm in arms}
accuracy = {arm:0 for arm in arms}
changes = {arm:0 for arm in arms}
for record in records:
    variants = record["variants"]
    assert set(variants) == set(keys)
    diffs, distances = [], []
    for key in keys:
        entry=variants[key]
        assert entry["labels"] == (["A","B"] if key[1]=="o" else ["B","A"])
        assert entry["corder"] == ([0,1] if key[0]=="o" else [1,0])
        second, gold = entry["labels"][1], entry["gold"]
        decisions, margins = {}, {}
        for arm in arms:
            a,b=entry[arm]
            assert math.isfinite(a) and math.isfinite(b)
            decisions[arm]="A" if a>=b else "B"
            margins[arm]=a-b if gold=="A" else b-a
        for arm in arms:
            rates[arm][key] += decisions[arm]==second
            accuracy[arm] += decisions[arm]==gold
            changes[arm] += decisions[arm]!=decisions["none"]
        diffs.append(int(decisions["q2l_full"]==second)-int(decisions["q2l_restore10"]==second))
        distances.append(abs(margins["q2l_full"]-margins["none"])-abs(margins["q2l_restore10"]-margins["none"]))
    video_diffs.append(statistics.mean(diffs))
    video_scores.append(statistics.mean(distances))

def describe(values):
    rng=random.Random(0)
    draws=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(10000))
    return {"mean":statistics.mean(values),"bootstrap95":[draws[249],draws[9749]]}

meta=header["meta"]
summary={"sha256":hashlib.sha256(raw).hexdigest(),"n":len(records),"requested":meta["n_per_task"],
         "gpu":meta["gpu"],"torch":meta["torch"],"readout":meta["readout"],"split_sha256":meta["split_sha256"],
         "dev_skip":meta["skip_n"],"q2l_heads_zero_based":meta["tops"]["q2l"],"forwards_counted":len(records)*len(arms)*len(keys),
         "second_choice_counts":rates,"correct_counts":accuracy,"changed_counts":changes,
         "primary_second_position_reduction":describe(video_diffs),"margin_recovery_nat_descriptive":describe(video_scores)}
with args.output.open("x") as f:
    json.dump(summary,f,indent=2)
    f.write("\n")
print(json.dumps(summary))
