#!/usr/bin/env python3
"""Explanatory slide figures (2026-12-04 revision): attention head, knockout, logit difference, selection steps,
head-count comparison and (optionally) four captioned case frames. Writes PNGs plus one pptx for Slides upload.

Illustrative weights/scores are labelled as such on the slides. The head-count bars are read from the saved dev run
(--counts hc_knock_AA_q2l_*.jsonl). Case frames come from extract_case_frames.py output; outputs stay out of git.
"""
import argparse, json, pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

BLUE, GREY, ORANGE, INK, PALE = '#2E5B8A', '#A3A7AD', '#C8581C', '#222222', '#EEF1F5'
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out', type=pathlib.Path, required=True); ap.add_argument('--font', required=True)
ap.add_argument('--counts', type=pathlib.Path, required=True); ap.add_argument('--frames', type=pathlib.Path)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
font_manager.fontManager.addfont(a.font)
plt.rcParams['font.family'] = font_manager.FontProperties(fname=a.font).get_name()
sizes = {}

def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis('off'); return fig, ax

def box(ax, x, y, w, h, text, size=18, fc=PALE, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.08', fc=fc, ec='#C5CBD3'))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, color=tc)

def arrow(ax, p, q, lw, color=BLUE):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', lw=lw, color=color, mutation_scale=14, shrinkA=0, shrinkB=0))

def save(fig, name):
    sizes[name] = [float(v) for v in fig.get_size_inches()]
    fig.savefig(a.out / f'{name}.png', dpi=220); plt.close(fig)

SRC = ['映像のコマ1', '映像のコマ5', '質問の文章']

def head_panel(ax, x0, title, weights, cut=None, strong=BLUE):
    ax.text(x0 + 2.0, 3.0, title, ha='center', fontsize=20, color=INK, weight='bold')
    ys = [2.3, 1.45, 0.6]
    for i, (s, y, wt) in enumerate(zip(SRC, ys, weights)):
        box(ax, x0, y - 0.27, 1.65, 0.54, s, 16)
        end = (x0 + 3.15, 1.45 + (ys[i] - 1.45) * 0.2)
        mx, my = x0 + 2.25, y + (end[1] - y) * 0.38
        if cut == i:
            ax.plot([x0 + 1.7, end[0]], [y, end[1]], ls=(0, (3, 3)), color=GREY, lw=1.5)
            ax.text((x0 + 1.7 + end[0]) / 2, (y + end[1]) / 2, '×', ha='center', va='center', fontsize=38, color=ORANGE)
        else:
            arrow(ax, (x0 + 1.7, y), end, 1.0 + 9 * wt)
        ax.text(mx, my + 0.24, '0' if cut == i else f'{wt:g}', ha='center', fontsize=18, color=ORANGE if cut == i else INK)
    box(ax, x0 + 3.2, 1.15, 0.85, 0.6, '質問', 18, fc='#DCE5EF')

fig, ax = canvas(9.0, 3.3)
head_panel(ax, 0.1, 'ヘッドA：映像を重く見る', [0.6, 0.3, 0.1])
head_panel(ax, 4.85, 'ヘッドB：文章を重く見る', [0.1, 0.2, 0.7])
ax.axvline(4.5, 0.05, 0.95, color='#D0D4DA', lw=1)
save(fig, 'head')

fig, ax = canvas(9.0, 3.3)
head_panel(ax, 0.1, '切る前', [0.6, 0.3, 0.1])
head_panel(ax, 4.85, '切った後', [0.86, 0.0, 0.14], cut=1)
arrow(ax, (4.28, 1.45), (4.72, 1.45), 4, GREY)
save(fig, 'knockout')

fig, ax = canvas(9.0, 2.9)
ax.set_ylim(-0.4, 2.5)
X = lambda v: 4.5 + v * 1.75
ax.add_patch(plt.Rectangle((X(-2.2), 0.85), X(0) - X(-2.2), 0.5, fc='#FBE4D6', ec='none'))
ax.add_patch(plt.Rectangle((X(0), 0.85), X(2.4) - X(0), 0.5, fc='#DCE5EF', ec='none'))
ax.text(X(-1.7), 1.1, '← Bを選ぶ', ha='center', va='center', fontsize=18)
ax.text(X(1.15), 1.1, 'Aを選ぶ →', ha='center', va='center', fontsize=18)
ax.plot([X(-2.2), X(2.4)], [0.85, 0.85], color=INK, lw=1.5)
for v in (-2, -1, 0, 1, 2):
    ax.plot([X(v), X(v)], [0.77, 0.85], color=INK, lw=1.2)
    ax.text(X(v), 0.52, f'{v:+d}' if v else '0', ha='center', fontsize=16)
ax.plot([X(0), X(0)], [0.85, 1.45], color=INK, lw=2)
for v, label, col in ((2, '通常\n+2（A）', BLUE), (0.5, '操作後の例①\n+0.5（A）', GREY), (-1, '操作後の例②\n−1（B）', ORANGE)):
    ax.plot(X(v), 1.5, 'o', ms=15, color=col)
    ax.text(X(v), 1.75, label, ha='center', va='bottom', fontsize=17, color=INK)
ax.annotate('', xy=(X(2), 0.22), xytext=(X(0.5), 0.22), arrowprops=dict(arrowstyle='<->', color=INK, lw=1.5))
ax.text(X(1.25), -0.15, '例①の通常からのずれ 1.5', ha='center', va='center', fontsize=16)
save(fig, 'logit')

fig, ax = canvas(9.0, 2.5)
steps = [('① 全部切る', '経路の接続を\nすべて遮断'), ('② 1個ずつ戻す', '全ヘッドを順に試し\n戻った量を記録\n（30動画の平均）'), ('③ 上位を固定', '戻った量が大きい\n順に10個')]
for i, (head, body) in enumerate(steps):
    x = 0.1 + i * 3.1
    box(ax, x, 0.1, 2.55, 2.3, '', fc=PALE)
    ax.text(x + 1.275, 1.95, head, ha='center', va='center', fontsize=20, weight='bold', color=BLUE)
    ax.text(x + 1.275, 0.9, body, ha='center', va='center', fontsize=17, linespacing=1.5)
    if i < 2: arrow(ax, (x + 2.6, 1.25), (x + 3.05, 1.25), 3, GREY)
save(fig, 'steps')

rows = [json.loads(l) for l in open(a.counts)][1:]
flip = lambda r, d: (r['base_margin'] + d > 0) != (r['base_margin'] > 0)
keys = [('0個\n(全遮断)', 'full'), ('1個', 'restore_top1'), ('2個', 'restore_top2'), ('3個', 'restore_top3'), ('5個', 'restore_top5'), ('10個', 'restore_top10')]
vals = [100 * sum(flip(r, r['d'][k]) for r in rows) / len(rows) for _, k in keys]
vals.append(100 * sum(flip(r, r['d'][f'restore_lm{i}']) for r in rows for i in range(10)) / (10 * len(rows)))
labels = [k for k, _ in keys] + ['無作為\n10個']
fig = plt.figure(figsize=(9.0, 3.1)); ax = fig.add_axes([0.1, 0.27, 0.89, 0.69])
xs = [0, 1, 2, 3, 4, 5, 6.4]
ax.bar(xs, vals, width=0.65, color=[GREY] * 5 + [BLUE, GREY])
for x, v in zip(xs, vals): ax.text(x, v + 1, f'{v:.0f}%', ha='center', fontsize=17)
ax.set_xticks(xs, labels, fontsize=15); ax.set_ylim(0, 49); ax.set_yticks([0, 20, 40])
ax.tick_params(axis='y', labelsize=15); ax.set_ylabel('回答が変わった割合（%）', fontsize=14)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
save(fig, 'count')
print('head-count percentages', [round(v, 1) for v in vals], 'n', len(rows))

if a.frames:
    from PIL import Image, ImageEnhance
    S = Image.open(a.frames); W, H, L, G = 380, 220, 48, 14
    picks = [(0, '① 着ている（0.5秒）'), (2, '② 片袖を抜く（2.5秒）'), (5, '③ 背中側で脱ぐ（5.6秒）'), (6, '④ 手に持つ（6.6秒）')]
    fig, ax = canvas(5.7, 4.0)
    for n, (k, cap) in enumerate(picks):
        x, y = (k % 4) * (W + G), (k // 4) * (H + L + G)
        im = ImageEnhance.Contrast(ImageEnhance.Brightness(S.crop((x, y + L, x + W, y + L + H))).enhance(1.7)).enhance(1.1)
        gx, gy = (n % 2) * 2.9, 2.03 - (n // 2) * 2.0
        w, h = 2.8, 2.8 * H / W
        ax.imshow(im, extent=(gx, gx + w, gy, gy + h), interpolation='lanczos')
        ax.text(gx + w / 2, gy + h + 0.07, cap, ha='center', va='bottom', fontsize=14)
    ax.set_xlim(0, 5.7); ax.set_ylim(0, 4.0)
    save(fig, 'frames4')

from pptx import Presentation
from pptx.util import Inches
P = Presentation(); P.slide_width, P.slide_height = Inches(10), Inches(5.625)
for name, (w, h) in sizes.items():
    P.slides.add_slide(P.slide_layouts[6]).shapes.add_picture(str(a.out / f'{name}.png'), 0, 0, width=Inches(w), height=Inches(h))
P.save(a.out / 'figures.pptx')
(a.out / 'sizes.json').write_text(json.dumps(sizes))
print(sizes)
