"""TOMATO cohort: every question once, ordered by task then json order. Entries [task_type, ordinal]. Also writes the null-control subset (every third base-id cluster) and cluster ids."""
import json, sys, glob, os
R = os.path.expanduser("~/external/tomato_root/jsons"); names = {"Count": "count.json", "Direction": "direction.json", "Rotation": "rotation.json", "ShapeTrend": "shape&trend.json", "VelocityFrequency": "velocity&frequency.json", "VisualCues": "visual_cues.json"}
cohort, meta = [], []
for t, f in names.items():
    for j, v in enumerate(json.load(open(f"{R}/{f}")).values()):
        cohort.append([t, j]); meta.append({"task": t, "ordinal": j, "key": v["key"], "cluster": v["key"].split("-")[0], "n_options": len(v["options"])})
clusters = sorted({m["cluster"] for m in meta}); ctrl = {c for i, c in enumerate(clusters) if i % 3 == 0}
for m in meta: m["null_control"] = m["cluster"] in ctrl
json.dump(cohort, open(sys.argv[1], "x")); json.dump(meta, open(sys.argv[2], "x"))
print(len(cohort), "questions", len(clusters), "clusters", sum(m["null_control"] for m in meta), "in null-control subset", sum(m["n_options"] for m in meta), "orders")
