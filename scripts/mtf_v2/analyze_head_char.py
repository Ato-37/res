"""knock files: primary = per video |d(restore layer-matched)| (mean over sets) - |d(restore top10)|, t CI at Bonferroni over 4 (2 paths x 2 tasks);
the rest secondary. attn files: segment attention of each top head vs the other heads of the same layer (exploratory, descriptive).
Usage: analyze_head_char.py FILE..."""
import json, sys
import numpy as np
from scipy import stats
def ci(x, k=1):
    x = np.asarray(x); h = stats.t.ppf(1 - .025 / k, len(x) - 1) * stats.sem(x); return f"{x.mean():+.4f} [{x.mean()-h:+.4f},{x.mean()+h:+.4f}]"
for f in sys.argv[1:]:
    L = [json.loads(l) for l in open(f)]; meta = L[0]["meta"]; rows = [r for r in L[1:] if "video" in r]; path = meta["pair"].split(":")[0]
    print(f"== {meta['mode']} {path} on {meta['task']} n={len(rows)}")
    s = np.sign([r["base_margin"] for r in rows])
    if meta["mode"] == "knock":
        V = lambda k: np.array([r["d"][k] for r in rows])
        G = lambda p: np.array([[v for k, v in r["d"].items() if k.startswith(p)] for r in rows])
        full = V("full"); lm = G("restore_lm"); top = V("restore_top10"); bt = V("block_top10"); bl = G("block_lm")
        prim = np.abs(lm).mean(1) - np.abs(top); BF = int(__import__("os").environ.get("BONF", 4)); h = stats.t.ppf(1 - .025 / BF, len(prim) - 1) * stats.sem(prim)
        print(f" PRIMARY |lm|-|top10| {ci(prim, 4)} SUPPORTED {bool(prim.mean() - h > 0)}")
        print(f" confidence recovery top10-lm {ci((top[:, None] - lm).mean(1) * s)}")
        flip = lambda d: np.mean([(r["base_margin"] + x > 0) != (r["base_margin"] > 0) for r, x in zip(rows, d)])
        for k in ["full"] + [f"restore_top{n}" for n in (1, 2, 3, 5, 10)]:
            print(f"   {k:14s} |d| {np.abs(V(k)).mean():.3f} conf {(V(k) * s).mean():+.3f} flips {flip(V(k)):.3f}")
        print(f"   restore_lm     |d| {np.abs(lm).mean():.3f} conf {(lm.mean(1) * s).mean():+.3f} flips {np.mean([flip(lm[:, i]) for i in range(lm.shape[1])]):.3f}")
        print(f"   block_top10    |d| {np.abs(bt).mean():.3f} conf {(bt * s).mean():+.3f} flips {flip(bt):.3f}")
        print(f"   block_lm       |d| {np.abs(bl).mean():.3f} conf {(bl.mean(1) * s).mean():+.3f} flips {np.mean([flip(bl[:, i]) for i in range(bl.shape[1])]):.3f}")
        print(f"   necessity |block_top10|-|block_lm| {ci(np.abs(bt) - np.abs(bl).mean(1))}")
    else:
        top = [f"{l},{h}" for l, h in meta["top"]]
        names = list(rows[0]["heads"][top[0]])
        grp = {"video": [n for n in names if n.startswith("frame")], "options": [n for n in names if n.startswith("option")], "letters": [n for n in names if n.startswith("letter")],
               "stem": ["stem"], "other_q": ["other_q"], "after": ["after"], "pre": ["pre"]}
        def mass(r, h, g): return sum(r["heads"][h].get(n, 0.0) for n in grp[g])
        def chosen(r, h):  # option text + letter of the option the model preferred minus the other (2-option tasks)
            if r["n_options"] != 2: return np.nan
            c = r["gold_index"] if r["base_margin"] > 0 else 1 - r["gold_index"]
            m = lambda i: r["heads"][h].get(f"option{i}", 0) + r["heads"][h].get(f"letter{i}", 0)
            return (m(c) - m(1 - c)) / max(m(c) + m(1 - c), 1e-9)
        qn = len(rows[0]["heads"]) 
        print("  head      " + " ".join(f"{g:>8s}" for g in grp) + "  chosen-other  frame-max")
        for h in top:
            l = h.split(",")[0]
            fr = np.array([[r["heads"][h][f"frame{i}"] for i in range(8)] for r in rows]); fm = np.mean(fr.max(1) / np.maximum(fr.sum(1), 1e-9))
            print(f"  {h:8s} " + " ".join(f"{np.mean([mass(r, h, g) for r in rows]):8.3f}" for g in grp) + f"  {np.nanmean([chosen(r, h) for r in rows]):+.3f}       {fm:.2f}")
            others = [k for k in rows[0]["heads"] if k.split(",")[0] == l and k not in top]
            print(f"   layer{l:>2s} " + " ".join(f"{np.mean([mass(r, o, g) for r in rows for o in others]):8.3f}" for g in grp))
        print("  frame profile (share of video attention), mean of top10:", np.round(np.mean([[r["heads"][h][f"frame{i}"] for i in range(8)] for r in rows for h in top], 0) / max(1e-9, np.mean([[r["heads"][h][f"frame{i}"] for i in range(8)] for r in rows for h in top], 0).sum()), 3).tolist())
