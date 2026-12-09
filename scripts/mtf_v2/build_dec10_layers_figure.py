"""Slide 7: layer ranges of the three pathways found effective in the prior work (Kim et al.; ranges as reported). Schematic of literature values, no own data.
Usage: build_dec10_layers_figure.py --out NEW_DIR"""
import argparse, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False, "axes.spines.right": False, "font.size": 16})
NAVY = "#305E85"
f, ax = plt.subplots(figsize=(8.6, 2.9))
for y, s, w, lab in [(2, 6, 10, "6–15層"), (1, 6, 15, "6–20層"), (0, 16, 10, "16–25層")]:
    ax.barh(y, w, left=s - .5, height=.55, color=NAVY); ax.text(s + w + .2, y, lab, va="center", fontsize=16)
ax.set_xlim(.5, 35); ax.set_xticks([1, 6, 15, 20, 25, 32]); ax.set_yticks([2, 1, 0], ["フレーム間", "動画→質問", "質問→末尾"]); ax.set_xlabel("モデルの層（全32層）", fontsize=16)
f.tight_layout(); f.savefig(a.out / "layers.png", dpi=220)
