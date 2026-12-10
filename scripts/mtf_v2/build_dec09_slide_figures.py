"""Slide figures for the interim deck (2026-12-09), drawn from saved result files only (no hand-entered values).
  disagree.png : slide 15, answer-change rate vs number of restored heads   <- results/mtf_head_count_20261205.json
  attn.png     : slide 16, where each selected q2l head attends from the last position (dev AA 156) <- hc_attn_AA_q2l_20261130.jsonl
  offset.png   : slide 17, agreement with the original answer: full block / best constant shift / top-10 restore <- results/mtf_offset_control_20261208.json
Usage: build_dec09_slide_figures.py --attn HC_ATTN.jsonl --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--attn", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc"))
a = ap.parse_args(); root = Path(__file__).resolve().parents[2]
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 15})
NAVY, GRAY, LGRAY, ORANGE, INK = "#305E85", "#8C949C", "#D3D8DD", "#D96B26", "#1F1F1F"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs = {}

# slide 15
hc = root / "results/mtf_head_count_20261205.json"; inputs["head_count"] = sha(hc)
rows = json.loads(hc.read_text())["rows"]; assert [r["k"] for r in rows] == list(range(11)) and all(r["n"] == 156 for r in rows)
xs = [r["k"] for r in rows]; ys = [100 * r["changed"] / r["n"] for r in rows]
f, ax = plt.subplots(figsize=(9.6, 3.6))
ax.axhline(5, color=ORANGE, ls="--", lw=1.5); ax.text(-.3, 6, "5%", color=ORANGE, va="bottom", ha="left")
ax.plot(xs, ys, "-", color=NAVY, lw=2.5); ax.scatter(xs[:-1], ys[:-1], color=NAVY, s=45, zorder=3); ax.scatter(xs[-1:], ys[-1:], color=ORANGE, s=70, zorder=4)
for k, off in ((0, (14, 8)), (5, (-6, -22)), (10, (0, 10))):
    ax.annotate(f"{ys[k]:.0f}%", (k, ys[k]), xytext=off, textcoords="offset points", ha="center", fontsize=17,
                color=ORANGE if k == 10 else NAVY)
ax.set_xticks(range(11)); ax.set_xlim(-.4, 11); ax.set_ylim(0, 46); ax.set_yticks([0, 20, 40]); ax.set_yticklabels(["0%", "20%", "40%"])
ax.set_xlabel("戻したヘッドの数"); ax.set_ylabel("元と違う答えに\nなる割合"); ax.grid(axis="y", color=LGRAY, lw=.8); ax.set_axisbelow(True)
f.tight_layout(); f.savefig(a.out / "disagree.png", dpi=220); plt.close(f)

# slide 16
L = [json.loads(x) for x in a.attn.read_text().splitlines() if x.strip()]; meta, recs = L[0]["meta"], L[1:]
assert meta["pair"] == "q2l:Action Antonym" and len(recs) == 156; inputs["attn"] = sha(a.attn)
sets = json.loads((root / "results/mtf_attention_control_sets_20261205.json").read_text())["q2l"]["top"]
assert [list(x) for x in meta["top"]] == [list(x) for x in sets]
top = [tuple(x) for x in meta["top"]]
def share(h):
    m = lambda k: float(np.mean([r["heads"][h][k] for r in recs]))
    return m("option0") + m("option1"), m("stem")
heads = top  # selection rank order (meta["top"]), 2026-12-10: the user asked for rank order instead of sorting by option share
opt = [100 * share(f"{l},{h}")[0] for l, h in heads]; stem = [100 * share(f"{l},{h}")[1] for l, h in heads]
layers = sorted({l for l, _ in top}); others = [k for k in recs[0]["heads"] if int(k.split(",")[0]) in layers and tuple(map(int, k.split(","))) not in top]
oth = [100 * share(k)[0] for k in others]
lab = [str(i + 1) for i in range(10)] + ["他の平均"]
vals_o = opt + [float(np.mean(oth))]; vals_s = stem + [float(np.mean([100 * share(k)[1] for k in others]))]
y = np.r_[np.arange(10, 0, -1) + 0.6, 0.0]  # a blank row separates the 10 chosen heads from the same-layer average
f, ax = plt.subplots(figsize=(8.4, 3.95))
ax.barh(y, vals_o, color=NAVY, height=.6, label="選択肢の文")
ax.barh(y, vals_s, left=vals_o, color="#9DB4C9", height=.6, label="質問文")
XO, XS = 117, 139  # value columns to the right of the bars (dark text on white, never on the bars)
ax.text(-0.02, y[0] + 1.0, "順位", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=16, color=INK); ax.text(XO, y[0] + 1.0, "選択肢", ha="center", va="bottom", fontsize=16, color=NAVY); ax.text(XS, y[0] + 1.0, "質問", ha="center", va="bottom", fontsize=16, color="#5C7A96")
for yi, o, st in zip(y, vals_o, vals_s):
    ax.text(XO, yi, f"{o:.0f}%", va="center", ha="center", color=INK, fontsize=16); ax.text(XS, yi, f"{st:.0f}%", va="center", ha="center", color=INK, fontsize=16)
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=16); ax.set_xlim(0, 150); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0%", "50%", "100%"]); ax.spines["bottom"].set_bounds(0, 100)
ax.set_xlabel("回答の直前の位置が各文に向ける注意の割合\n（遮断なしの通常の実行、Action Antonym 156本の平均）", loc="left", linespacing=1.15); ax.legend(loc="lower center", bbox_to_anchor=(0.36, 0.99), ncol=2, frameon=False, fontsize=16, handlelength=1.4, handleheight=1.0)
f.tight_layout(); f.savefig(a.out / "attn.png", dpi=220); plt.close(f)

# slide 17
oc = root / "results/mtf_offset_control_20261208.json"; inputs["offset"] = sha(oc); d = json.loads(oc.read_text())
tasks = [("AA_original", "動作"), ("ST_original", "場面")]; conds = [("agree_full_block", "全部切る", LGRAY), ("agree_best_constant_shift", "全動画に同じ点を足す", GRAY), ("agree_top10", "10個を戻す", NAVY)]
f, ax = plt.subplots(figsize=(9.6, 3.9)); w = .26
for i, (key, name, c) in enumerate(conds):
    v = [100 * d[t][key] / d[t]["n"] for t, _ in tasks]; xs = np.arange(2) + (i - 1) * w
    ax.bar(xs, v, w * .66, color=c, label=name)
    for x, vv in zip(xs, v): ax.text(x, vv + 1.5, f"{vv:.0f}%", ha="center", fontsize=15, color=INK)
ax.set_xticks(range(2)); ax.set_xticklabels([f"{n}（{d[t]['n']}本）" for t, n in tasks]); ax.set_ylim(0, 108); ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0%", "50%", "100%"])
ax.set_ylabel("元と同じ答えの割合"); ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=15, handlelength=1.8, handleheight=1.2, columnspacing=1.6)
f.tight_layout(); f.savefig(a.out / "offset.png", dpi=220); plt.close(f)

(a.out / "manifest.json").write_text(json.dumps({"inputs_sha256": inputs, "script_sha256": sha(__file__), "matplotlib": matplotlib.__version__,
    "font_sha256": sha(a.font), "figures_sha256": {p: sha(a.out / p) for p in ("disagree.png", "attn.png", "offset.png")}}, indent=2))
print("ok", a.out)
