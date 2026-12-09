"""Pooled-task head selection (protocol: experiments/2026-12-09_pooled_heads_protocol.md).
Per-task score s_t(h) = select_loo_conf.py score (the rule that produced the frozen AA10): mean over videos of (d_restore_one - d_full) * sign(base_margin); z_t = s_t / SD over the 320 heads (no centering);
P10 = top-10 heads by mean z over tasks. Also writes descriptive diagnostics (rank correlations between tasks, split-half within task, overlap with AA10, per-task top-10).
Usage: select_pooled.py OUT.json TASK=FILE [TASK=FILE ...]   (one LOO jsonl per task, q2l, 30 videos x 320 heads)"""
import json, sys
import numpy as np
from scipy.stats import spearmanr

def load(f):
    D, full, base, order = {}, {}, {}, []
    for line in open(f):
        try: r = json.loads(line)
        except ValueError: continue
        if "path" not in r: continue
        assert r["path"] == "q2l"
        D[(r["video"], r["layer"], r["head"])] = r["d"]; full[r["video"]] = r["d_full"]; base[r["video"]] = r["base_margin"]
        if r["video"] not in order: order.append(r["video"])
    heads = sorted({k[1:] for k in D}); vids = order
    assert len(heads) == 320 and len(vids) == 30, (len(heads), len(vids))
    assert all((v, *h) in D for v in vids for h in heads), "incomplete"
    return D, full, base, vids, heads

def score(D, full, base, vids, heads):
    mf = float(np.mean([full[v] * np.sign(base[v]) for v in vids]))
    return {h: float(np.mean([(D[(v, *h)] - full[v]) * np.sign(base[v]) for v in vids])) for h in heads}, mf

def main(out, specs):
    S, info, halves = {}, {}, {}
    for spec in specs:
        t, f = spec.split("=", 1); D, full, base, vids, heads = load(f)
        S[t], mf = score(D, full, base, vids, heads)
        a, _ = score(D, full, base, vids[:15], heads); b, _ = score(D, full, base, vids[15:], heads)
        top50 = sorted(heads, key=lambda h: -S[t][h])[:50]
        halves[t] = {"spearman_all320": float(spearmanr([a[h] for h in heads], [b[h] for h in heads])[0]),
                     "spearman_top50_by_full": float(spearmanr([a[h] for h in top50], [b[h] for h in top50])[0])}
        info[t] = {"n_videos": len(vids), "mean_conf_full": mf}
    heads = sorted(next(iter(S.values())).keys())
    Z = {t: {h: S[t][h] / np.std(list(S[t].values())) for h in heads} for t in S}
    pooled = {h: float(np.mean([Z[t][h] for t in Z])) for h in heads}
    p10 = sorted(heads, key=lambda h: -pooled[h])[:10]
    aa10 = json.load(open("results/mtf_attention_control_sets_20261205.json"))["q2l"]["top"]
    ts = sorted(S)
    corr = {f"{a}~{b}": float(spearmanr([S[a][h] for h in heads], [S[b][h] for h in heads])[0]) for i, a in enumerate(ts) for b in ts[i + 1:]}
    res = {"tasks": ts, "info": info, "P10": [list(h) for h in p10], "P10_pooled_z": [pooled[h] for h in p10],
           "P10_per_task_z": {t: [Z[t][h] for h in p10] for t in ts}, "AA10": aa10, "overlap_P10_AA10": len({tuple(x) for x in aa10} & set(p10)),
           "per_task_top10": {t: [list(h) for h in sorted(heads, key=lambda h: -S[t][h])[:10]] for t in ts},
           "task_rank_corr_all320": corr, "split_half": halves}
    json.dump(res, open(out, "x"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
