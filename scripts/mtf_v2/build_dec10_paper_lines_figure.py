"""Compose the original Map the Flow (Kim et al., ICLR 2026, arXiv 2510.13251v2) line charts for the appendix.
Left: Fig. 2 (cross-frame edges blocked, Action Antonym); right: Fig. 3 (video->question, question->last, ..., Action Antonym).
Inputs are the paper's own PNGs (downloaded from arxiv.org/html/2510.13251v2/figs/images/tvbench/...); no data are re-plotted.
Usage: build_dec10_paper_lines_figure.py --dir DIR_WITH_PNGS --out OUT.png  (DIR has if_AA.png if_leg.png 00_Action_Antonym.png legend.png)"""
import argparse
from pathlib import Path
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--dir", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
L = lambda n: Image.open(a.dir / n).convert("RGBA")
def flat(im):
    bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3]); return bg
pl, pr = flat(L("if_AA.png")), flat(L("00_Action_Antonym.png"))
from PIL import ImageDraw, ImageFont
FONT = ImageFont.truetype("/mnt/c/Windows/Fonts/meiryo.ttc", 52)
W = 800; gap, LEG = 40, 290
canvas = Image.new("RGB", (2 * W + gap, pl.height + LEG), "white")
canvas.paste(pl, (0, 0)); canvas.paste(pr, (W + gap, 0))
d = ImageDraw.Draw(canvas)
def key(x, y, color, text):
    d.line([(x, y + 30), (x + 50, y + 30)], fill=color, width=6); d.text((x + 62, y), text, font=FONT, fill=(35, 35, 35))
y0 = pl.height + 8
key(10, y0, (76, 175, 74), "フレーム間（動画学習あり）")
key(10, y0 + 68, (247, 129, 191), "フレーム間（動画学習なし）")
x0 = W + gap + 10
key(x0, y0, (152, 78, 163), "動画→質問"); key(x0 + 400, y0, (228, 26, 28), "末尾→末尾")
key(x0, y0 + 68, (255, 127, 0), "質問→末尾"); key(x0 + 400, y0 + 68, (55, 126, 184), "動画→末尾")
d.text((10, y0 + 148), "縦軸：元の回答の確率の変化（%）、横軸：遮断した層（Kim et al., 2026）", font=ImageFont.truetype("/mnt/c/Windows/Fonts/meiryo.ttc", 38), fill=(80, 80, 80))
canvas.save(a.out); print(canvas.size)
