"""Schematic (no data): how the prior work's Attention Knockout slides a 9-layer blocking window over the 32 layers (k=9, Geva et al. 2023; the paper's default).
Rows show three example window positions; the window is shifted one layer at a time. Usage: build_dec10_window_figure.py --out NEW_DIR"""
import argparse, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "font.size": 16})
NAVY, LG, INK = "#305E85", "#E3E7EB", "#1F1F1F"
rows = [(1, "層1〜9を遮断"), (2, "層2〜10を遮断"), (None, ""), (24, "層24〜32を遮断")]
f, ax = plt.subplots(figsize=(8.8, 2.75)); ax.axis("off"); ax.set_xlim(-15.5, 51); ax.set_ylim(-1.55, 4.2)
for i, (s, lab) in enumerate(rows):
    y = 3.2 - i * 1.05
    ax.text(-0.6, y + 0.35, lab, ha="right", va="center", fontsize=16, color=INK)
    if s is None:
        ax.text(16.5, y + 0.35, "⋮", ha="center", va="center", fontsize=20, color=INK); continue
    for L in range(1, 33):
        ax.add_patch(Rectangle((L - 1, y), 0.92, 0.7, fc=NAVY if s <= L < s + 9 else LG, ec="none"))
    ax.text(33.6, y + 0.35, "→ 確率の変化を記録", ha="left", va="center", fontsize=16, color=INK)
for L in (1, 8, 16, 24, 32): ax.text(L - 0.54, -0.45, str(L), ha="center", va="center", fontsize=16, color=INK)
ax.text(16, -1.3, "モデルの層（全32層）", ha="center", va="center", fontsize=16, color=INK)
f.tight_layout(); f.savefig(a.out / "window.png", dpi=220)
