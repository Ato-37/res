"""Appendix figures for the free-form (no options) vs multiple-choice comparison on TVBench test (AA 134, ST 86).
 ff_paths.png   : how much cutting each path fully changes the original answer's log-probability (nat), by answer format
 ff_restore.png : free-form, video->last path: share of videos whose answer equals the normal answer when fully cut / 10 random heads restored (mean of 10 sets) / selected top-10 restored
Input: results/mtf_format_compare_20261208.json. Usage: build_dec09_freeform_figures.py --root ~/res_mtf_local --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 17})
NAVY, GRAY, LGRAY, TINT, INK = "#305E85", "#8C949C", "#D3D8DD", "#9DB4C9", "#1F1F1F"
src = a.root / "results/mtf_format_compare_20261208.json"; D = json.loads(src.read_text())["tasks"]
TASKS = [("Action Antonym", "動作"), ("Scene Transition", "場面")]
PATHS = [("q2l", "質問→末尾"), ("v2q", "動画→質問"), ("v2l", "動画→末尾")]

f, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, (tk, tn) in zip(axes, TASKS):
    n = D[tk]["n"]; x = np.arange(3); w = .36
    mc = [D[tk]["cells"][p]["mc"]["abs_full"]["mean"] for p, _ in PATHS]; ff = [D[tk]["cells"][p]["ff"]["abs_full"]["mean"] for p, _ in PATHS]
    b1 = ax.bar(x - w / 2, mc, w, color=TINT, label="多肢選択"); b2 = ax.bar(x + w / 2, ff, w, color=NAVY, label="自由記述")
    for b, v in list(zip(b1, mc)) + list(zip(b2, ff)): ax.text(b.get_x() + b.get_width() / 2, v + .02, f"{v:.2f}", ha="center", fontsize=14, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([pn for _, pn in PATHS]); ax.set_title(f"{tn}（{n}本）", fontsize=18); ax.set_ylim(0, 1.0)
axes[0].set_ylabel("元の答えの確率の変化（nat）"); axes[1].legend(frameon=False, loc="upper left", fontsize=16)
f.tight_layout(); f.savefig(a.out / "ff_paths.png", dpi=200); plt.close(f)

stats = {}
f, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharex=True)
labels = ["全部切る", "無作為な10個を戻す", "選んだ10個を戻す"]
for ax, (tk, tn) in zip(axes, TASKS):
    c = D[tk]["cells"]["v2l"]["ff"]; n = D[tk]["n"]; t = c["top1_changed"]
    v = [100 * (1 - t["full"] / n), 100 * (1 - t["random_mean"] / n), 100 * (1 - t["restore_top10"] / n)]; stats[tn] = {"n": n, "pct_same_answer": [round(x, 2) for x in v]}
    y = np.arange(3)[::-1]; ax.barh(y, v, color=[LGRAY, GRAY, NAVY], height=.62)
    for yi, x in zip(y, v): ax.text(x + 1.5, yi, f"{x:.0f}%", va="center", fontsize=17, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(labels if ax is axes[0] else [""] * 3); ax.set_xlim(0, 118); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0%", "50%", "100%"])
    ax.set_title(f"{tn}（{n}本）", fontsize=18); ax.set_xlabel("元と同じ答えの割合", fontsize=15)
f.tight_layout(); f.savefig(a.out / "ff_restore.png", dpi=200); plt.close(f)
json.dump({"script": "build_dec09_freeform_figures.py", "input_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "restore_stats": stats},
          open(a.out / "freeform_figures_manifest.json", "x"), indent=1, ensure_ascii=False)
print(stats)
