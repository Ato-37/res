"""Frozen AA10 vs other q2l heads in the direct-readout logit lens (exploratory, descriptive). Video = unit.
Per task and bag: mean(AA10) - mean(other 310), video bootstrap 95% CI; percentile of AA10 among 10000 layer-matched random 10-sets (head means over videos);
rank of each AA10 head among 320; most frequent top-20 tokens per AA10 head."""
import json, sys, argparse, random
from collections import Counter
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", required=True); a = ap.parse_args()
res = {}
for f in a.files:
    lines = [json.loads(l) for l in open(f)]; meta, rows = lines[0]["meta"], lines[1:]
    top = [f"{l},{h}" for l, h in meta["top"]]; keys = list(rows[0]["temporal"]); other = [k for k in keys if k not in top]
    out = {"n_videos": len(rows), "bags": {}}
    for bag in [b for b in ("temporal", "action_paper", "action_generic", "option") if b in rows[0]]:
        M = np.array([[r[bag][k] for k in keys] for r in rows]); ix = {k: i for i, k in enumerate(keys)}
        d = M[:, [ix[k] for k in top]].mean(1) - M[:, [ix[k] for k in other]].mean(1)
        rng = np.random.default_rng(0); boot = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
        hm = M.mean(0); rr = random.Random(0)
        layers = Counter(k.split(",")[0] for k in top)
        pool = {l: [k for k in other if k.split(",")[0] == l] for l in layers}
        null = np.array([np.mean([hm[ix[k]] for l, c in layers.items() for k in rr.sample(pool[l], c)]) for _ in range(10000)])
        t = np.mean([hm[ix[k]] for k in top])
        order = np.argsort(-hm); rank = {keys[i]: int(r) + 1 for r, i in enumerate(order)}
        out["bags"][bag] = {"top10_mean": float(t), "other_mean": float(hm[[ix[k] for k in other]].mean()), "diff": float(d.mean()),
            "diff_ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], "layer_matched_null_mean": float(null.mean()),
            "share_of_random_sets_at_or_above_top10": float((null >= t).mean()), "top10_head_ranks_of_320": {k: rank[k] for k in top},
            "top5_heads_overall": [[keys[i], float(hm[i])] for i in order[:5]]}
    if "best_rank" in rows[0]:  # share of (video, head) pairs with a bag token in the top-k, AA10 vs other heads
        out["topk"] = {b: {k: {g: float(np.mean([[r["best_rank"][b][h] <= k for h in hs] for r in rows])) for g, hs in (("top10", top), ("other", other))} for k in (1, 5, 20)} for b in rows[0]["best_rank"]}
        for b, v in out["topk"].items(): print(" ", meta["task"], b, {k: (round(100 * x["top10"], 2), round(100 * x["other"], 2)) for k, x in v.items()})
    out["top_tokens"] = {k: [w for w, _ in Counter(t for r in rows for t in r["top20"][k]).most_common(15)] for k in top}
    res[meta["task"]] = out
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
for task, o in res.items():
    print("==", task, o["n_videos"])
    for b, v in o["bags"].items():
        print(f"  {b}: top10 {v['top10_mean']:.3f} other {v['other_mean']:.3f} diff {v['diff']:.3f} CI {v['diff_ci95'][0]:.3f},{v['diff_ci95'][1]:.3f}  random>=top10 {v['share_of_random_sets_at_or_above_top10']:.4f}  ranks {list(v['top10_head_ranks_of_320'].values())}")
    for k, w in o["top_tokens"].items(): print("   ", k, w)
