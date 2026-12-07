"""Layer ranges reported by Map the Flow, as a reproducible Matplotlib chart."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


OUT = "/tmp/mtf-paper-layers.png"
FONT = font_manager.FontProperties(fname="/mnt/c/Windows/Fonts/YuGothM.ttc")
RANGES = (
    ("フレーム間", 6, 15),
    ("動画→質問", 6, 20),
    ("質問→末尾", 16, 25),
)
BLUE, INK, GRID = "#315F85", "#232323", "#D5DDE2"

fig, ax = plt.subplots(figsize=(12, 5), dpi=200, facecolor="white")
ax.set_facecolor("white")
for y, (name, first, last) in zip((2, 1, 0), RANGES):
    ax.barh(y, last - first + 1, left=first - 0.5, height=0.55, color=BLUE, edgecolor="none")
    ax.text(last + 0.8, y, f"{first}–{last}", va="center", ha="left", fontsize=27, color=INK, fontproperties=FONT)

ax.set_xlim(0.5, 32.5)
ax.set_ylim(-0.55, 2.55)
ax.set_yticks((2, 1, 0), (row[0] for row in RANGES), fontproperties=FONT, fontsize=31, color=INK)
ax.set_xticks((1, 6, 15, 20, 25, 32))
ax.set_xticklabels(("1", "6", "15", "20", "25", "32"), fontproperties=FONT, fontsize=23, color=INK)
ax.tick_params(axis="both", length=0, pad=15)
ax.grid(axis="x", color=GRID, linewidth=1.4)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.spines["bottom"].set_linewidth(1.4)
ax.set_xlabel("モデルの層（全32層）", fontproperties=FONT, fontsize=23, color=INK, labelpad=14)
fig.subplots_adjust(left=0.255, right=0.955, top=0.91, bottom=0.22)
fig.savefig(OUT, dpi=200, facecolor="white")
print(OUT)
