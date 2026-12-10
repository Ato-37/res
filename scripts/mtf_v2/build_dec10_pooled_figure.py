"""Pooled figure (held-out test videos + extra dev videos 31+, disjoint; AA10 was selected on Action Antonym dev only, so neither set was used for selection).
Pooling was requested by the user after the extra cohort finished (post hoc); per-source results remain in build_dec10_extra_cohort_figure.py. Usage: build_dec10_pooled_figure.py --test_dir DIR --extra_dir DIR --out NEW_DIR

Original docstring: Extra-cohort figure (dev videos 31+, not used for any head selection; reported separately from test, never pooled with it).
Agreement with the original (no-intervention) answer: fully blocked path / frozen AA10 restored / mean of 10 random 10-head sets restored.
Wilson 95% intervals (video = unit) for the full / AA10 bars. Usage: build_dec10_extra_cohort_figure.py --outputs DIR --out NEW_DIR [--path q2l|v2q]"""
import argparse, hashlib, json, math, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--test_dir", type=Path, required=True); ap.add_argument("--extra_dir", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False, "axes.spines.right": False, "font.size": 16})
NAVY, GRAY, LGRAY, INK = "#305E85", "#8C949C", "#D3D8DD", "#1F1F1F"
TASKS = [("Action Sequence", ["T:test_AS.jsonl", "E:dev31_AS.jsonl"], 2), ("Moving Direction", ["T:test_MD.jsonl", "T:test_MD_resume_20261209.jsonl", "E:dev31_MD.jsonl"], 4), ("Object Count", ["T:test_OC.jsonl", "T:test_OC_resume_20261209.jsonl", "E:dev31_OC.jsonl"], 4)]
inputs, stats = {}, {}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)
def load(names):
    out = {}
    for n in names:
        p = (a.test_dir if n[0] == "T" else a.extra_dir) / n[2:]; inputs[n] = hashlib.sha256(p.read_bytes()).hexdigest()
        for line in p.read_text().splitlines()[1:]:
            if line.strip():
                r = json.loads(line); assert r["video"] not in out, "duplicate/overlapping video"; out[r["video"]] = r
    return list(out.values())
def agree(R, path):
    same = lambda k: np.array([r["fmt"]["mc"]["cells"][path][k]["top1"] == r["fmt"]["mc"]["normal"]["top1"] for r in R], float)
    rnd = np.mean([same(f"restore_lm{i}") for i in range(10)])
    f, t = same("full"), same("restore_top10")
    return dict(full=100 * f.mean(), top10=100 * t.mean(), rand=100 * rnd, k_full=int(f.sum()), k_top10=int(t.sum()),
                ci_full=wilson(int(f.sum()), len(R)), ci_top10=wilson(int(t.sum()), len(R)), top10_only_gain=int(((t == 1) & (f == 0)).sum()), top10_only_loss=int(((t == 0) & (f == 1)).sum()))
data = {t: load(fn) for t, fn, _ in TASKS}
for t, R in data.items(): stats[t] = {"n": len(R), **{p: agree(R, p) for p in ("q2l", "v2q")}}
labels = ["全遮断", "有効ヘッド10個", "ランダム10個"]; cols = [LGRAY, NAVY, GRAY]
for path in ("q2l", "v2q"):
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.7), sharex=True)
    for ax, (t, _, nc) in zip(axes, TASKS):
        s = stats[t][path]; v = [s["full"], s["top10"], s["rand"]]; y = np.arange(3)[::-1]; ax.barh(y, v, color=cols, height=.62)
        for yi, x in zip(y, v): ax.text(x + 3, yi, f"{x:.0f}%", va="center", fontsize=16, color=INK, zorder=5, bbox=dict(fc="white", ec="none", pad=2.5))
        ax.set_yticks(y); ax.set_yticklabels(labels if ax is axes[0] else [""] * 3); ax.set_xlim(0, 125); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0%", "50%", "100%"])
        ax.set_title(f"{t}\n（{nc}択・{len(data[t])}本）", fontsize=16, pad=26); ch = 100 / nc; ax.set_ylim(-0.5, 2.95)
        ax.plot([ch, ch], [-0.5, 2.38], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1); ax.text(ch, 2.5, f"偶然 {ch:.0f}%", ha="center", va="bottom", fontsize=16, color=INK)
    fig.supxlabel("元の答えと一致する割合", fontsize=16); fig.tight_layout(); fig.savefig(a.out / f"pooled_{path}.png", dpi=200); plt.close(fig)
json.dump({"script": "build_dec10_pooled_figure.py", "inputs_sha256": inputs, "stats": stats}, open(a.out / "pooled_manifest.json", "x"), indent=1, ensure_ascii=False)
print(json.dumps({t: {p: {k: (round(x, 1) if isinstance(x, float) else x) for k, x in s[p].items() if k in ("full", "top10", "rand", "ci_full", "ci_top10")} for p in ("q2l", "v2q")} | {"n": s["n"]} for t, s in stats.items()}, ensure_ascii=False, indent=1))
