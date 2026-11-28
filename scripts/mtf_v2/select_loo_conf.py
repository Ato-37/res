"""Top-10 heads, confidence-change endpoint: score = mean over videos of (d_restore_one - d_full) * sign(base_margin)
(positive = restoring the head gives back confidence in the model's own side). Needs every head of the range x 30 videos.
Usage: select_loo_conf.py OUT.json FILE..."""
import json, sys
import numpy as np
SIZE = {"v2q": 480, "q2l": 320, "ff": 320}
D, full, base = {}, {}, {}
for f in sys.argv[2:]:
    for line in open(f):
        try: r = json.loads(line)
        except ValueError: continue
        if "path" not in r: continue
        k = (r["path"], r["task"], r["video"]); D[(*k, r["layer"], r["head"])] = r["d"]; full[k] = r["d_full"]; base[k] = r["base_margin"]
res = {}
for path, task in sorted({k[:2] for k in D}):
    vids = sorted({k[2] for k in D if k[:2] == (path, task)}); heads = sorted({k[3:] for k in D if k[:2] == (path, task)})
    miss = sum((path, task, v, *h) not in D for v in vids for h in heads); assert miss == 0 and len(heads) == SIZE[path] and len(vids) == 30, (len(vids), len(heads), miss)
    score = {h: float(np.mean([(D[(path, task, v, *h)] - full[(path, task, v)]) * np.sign(base[(path, task, v)]) for v in vids])) for h in heads}
    top = sorted(heads, key=lambda h: -score[h])[:10]; x = np.array(list(score.values()))
    res[f"{path}:{task}"] = {"direction": 1.0, "endpoint": "confidence", "n_videos": len(vids), "mean_conf_full": float(np.mean([full[(path, task, v)] * np.sign(base[(path, task, v)]) for v in vids])),
                            "top": [list(h) for h in top], "top_scores": [score[h] for h in top], "score_quantiles": np.quantile(x, [0, .05, .5, .95, 1]).tolist()}
json.dump(res, open(sys.argv[1], "x"), indent=1); print(json.dumps(res, indent=1))
