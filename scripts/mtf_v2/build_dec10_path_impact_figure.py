"""Appendix slide: share of videos whose answer changes when one whole path is blocked, in the same style as the main-slide bar charts.
Frozen published counts (Action Antonym dev, 156 videos; same values as render_unified_deck_graphs.py): frame 30, video->question 60, question->last 62.
Usage: build_dec10_path_impact_figure.py --out NEW_DIR"""
import argparse, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False, "axes.spines.right": False, "font.size": 16})
NAVY, GRAY, INK = "#305E85", "#8C949C", "#1F1F1F"
n, counts = 156, [30, 60, 62]
v = [100 * c / n for c in counts]
fg, ax = plt.subplots(figsize=(8.9, 3.6)); y = [2, 1, 0]
ax.barh(y, v, color=[GRAY, NAVY, NAVY], height=.62)
for yi, x in zip(y, v): ax.text(x + 1, yi, f"{x:.1f}%", va="center", fontsize=16, color=INK)
ax.set_yticks(y); ax.set_yticklabels(["フレーム間", "動画→質問", "質問→末尾"]); ax.set_xlim(0, 50); ax.set_ylim(-.5, 2.5)
ax.set_xticks([0, 10, 20, 30, 40, 50]); ax.set_xticklabels([f"{t}%" for t in (0, 10, 20, 30, 40, 50)])
ax.set_xlabel("遮断なしと答えが変わる割合（Action Antonym 156本）", fontsize=16, labelpad=10)
fg.tight_layout(); fg.savefig(a.out / "path_impact.png", dpi=200)
