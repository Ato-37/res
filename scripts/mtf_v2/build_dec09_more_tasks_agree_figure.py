"""Slide figure: share of videos whose answer equals the normal answer, on three held-out TVBench tasks (AS/MD/OC test, multiple choice),
q2l path: fully blocked / 10 random heads restored (mean of the 10 random sets) / the fixed top-10 heads restored (selected on dev Action Antonym, not re-selected).
Same metric and style as restore.png (slide 13). Inputs: more_tasks_20261208/test_*.jsonl (shards comma-joined, duplicates rejected).
Usage: build_dec09_more_tasks_agree_figure.py --outputs ~/external/mtf_v2/outputs/more_tasks_20261208 --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--outputs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 16})
NAVY, GRAY, LGRAY, INK = "#305E85", "#8C949C", "#D3D8DD", "#1F1F1F"
TASKS = [("Action Sequence", ["test_AS.jsonl"], 2), ("Moving Direction", ["test_MD.jsonl", "test_MD_resume_20261209.jsonl"], 4),
         ("Object Count", ["test_OC.jsonl", "test_OC_resume_20261209.jsonl"], 4)]
inputs, stats = {}, {}

def load(names):
    out = {}
    for n in names:
        p = a.outputs / n; inputs[n] = hashlib.sha256(p.read_bytes()).hexdigest()
        for line in p.read_text().splitlines()[1:]:
            if line.strip():
                r = json.loads(line); assert r["video"] not in out, "duplicate video"; out[r["video"]] = r
    return list(out.values())

def agree(R):
    same = lambda k: [r["fmt"]["mc"]["cells"]["q2l"][k]["top1"] == r["fmt"]["mc"]["normal"]["top1"] for r in R]
    return [100 * np.mean(same("full")), 100 * np.mean(same("restore_top10")), 100 * np.mean([np.mean(same(f"restore_lm{i}")) for i in range(10)])]

labels = ["全遮断", "有効ヘッド10個", "ランダム10個"]; cols = [LGRAY, NAVY, GRAY]
fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.7), sharex=True)
for ax, (t, fs, nc) in zip(axes, TASKS):
    R = load(fs); v = agree(R); stats[t] = {"n": len(R), "pct_same_answer": [round(x, 2) for x in v]}
    y = np.arange(3)[::-1]; ax.barh(y, v, color=cols, height=.62)
    for yi, x in zip(y, v): ax.text(x + 3, yi, f"{x:.0f}%", va="center", fontsize=16, color=INK, zorder=5, bbox=dict(fc="white", ec="none", pad=2.5, alpha=1))
    ax.set_yticks(y); ax.set_yticklabels(labels if ax is axes[0] else [""] * 3); ax.set_xlim(0, 125)
    ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0%", "50%", "100%"]); ax.set_title(f"{t}\n（{nc}択・{len(R)}本）", fontsize=16, pad=26)
    ch = 100 / nc; ax.set_ylim(-0.5, 2.95)
    ax.plot([ch, ch], [-0.5, 2.38], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1); ax.text(ch, 2.5, f"偶然 {ch:.0f}%", ha="center", va="bottom", fontsize=16, color=INK)
fig.supxlabel("元の答えと一致する割合", fontsize=16); fig.tight_layout(); fig.savefig(a.out / "more_tasks_agree.png", dpi=200)
json.dump({"script": "build_dec09_more_tasks_agree_figure.py", "inputs_sha256": inputs, "stats": stats}, open(a.out / "more_tasks_agree_manifest.json", "x"), indent=1, ensure_ascii=False)
print(json.dumps(stats, ensure_ascii=False))
