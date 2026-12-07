"""Top-10 heads from flow_open_ended_loo.py output (same rule as select_loo.py): score = mean_v (d_restore_one - d_full) * -sign(mean d_full).
Needs every (layer, head) x every cohort video. Usage: select_open_ended_loo.py OUT.json FILE... [--n_videos 30 --n_heads 480]"""
import json, sys
import numpy as np
args = [x for x in sys.argv[1:]]; nv = 30; nh = 480
if "--n_videos" in args: i = args.index("--n_videos"); nv = int(args[i + 1]); del args[i:i + 2]
if "--n_heads" in args: i = args.index("--n_heads"); nh = int(args[i + 1]); del args[i:i + 2]
out, files = args[0], args[1:]; D = {}; full = {}
for f in files:
    for line in open(f):
        try: r = json.loads(line)
        except ValueError: continue
        if "layer" not in r: continue
        D[(r["video"], r["layer"], r["head"])] = r["d"]; full[r["video"]] = r["d_full"]
vids = sorted(full); heads = sorted({k[1:] for k in D})
miss = sum((v, *h) not in D for v in vids for h in heads); assert miss == 0 and len(heads) == nh and len(vids) == nv, (len(vids), len(heads), miss)
mf = float(np.mean([full[v] for v in vids])); s = -np.sign(mf)
score = {h: float(s * np.mean([D[(v, *h)] - full[v] for v in vids])) for h in heads}
top = sorted(heads, key=lambda h: -score[h])[:10]
res = {"v2l:Action Antonym": {"direction": float(s), "mean_d_full": mf, "n_videos": len(vids), "top": [list(h) for h in top], "top_scores": [score[h] for h in top],
       "score_quantiles": np.quantile(list(score.values()), [0, .05, .5, .95, 1]).tolist()}}
json.dump(res, open(out, "x"), indent=1); print(json.dumps(res, indent=1))
