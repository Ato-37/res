"""Slide 15: answer-agreement rate (100 - answer-change rate) (dev Action Antonym 156, q2l path) vs number of restored top-ranked heads (k=0..10).
Descriptive only; 10 was fixed before evaluation, so no threshold line is drawn. Input: results/mtf_head_count_20261205.json
Usage: build_dec09_headcount_figure.py --root ~/res_mtf_local --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 16})
NAVY, LGRAY = "#305E85", "#D3D8DD"
hc = a.root / "results/mtf_head_count_20261205.json"
rows = json.loads(hc.read_text())["rows"]; assert [r["k"] for r in rows] == list(range(11)) and all(r["n"] == 156 for r in rows)
xs = [r["k"] for r in rows]; ys = [100 * (1 - r["changed"] / r["n"]) for r in rows]
f, ax = plt.subplots(figsize=(8.4, 3.0))
ax.plot(xs, ys, "-", color=NAVY, lw=2.5); ax.scatter(xs, ys, color=NAVY, s=45, zorder=3)
for k, off, txt in ((0, (34, 12), "全遮断 60%"), (10, (4, 14), "10個 96%")):
    ax.annotate(txt, (k, ys[k]), xytext=off, textcoords="offset points", ha="center", fontsize=16, color=NAVY)
ax.axhline(50, color="#1F1F1F", lw=1.2, ls=(0, (4, 3)), zorder=1); ax.text(10.9, 47, "偶然 50%", ha="right", va="top", fontsize=16, color="#1F1F1F")
ax.set_xticks(range(11)); ax.set_xlim(-.6, 11); ax.set_ylim(0, 112); ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0%", "50%", "100%"])
ax.set_xlabel("戻したヘッドの数（上位から）"); ax.set_ylabel("元の答えと一致する割合"); ax.grid(axis="y", color=LGRAY, lw=.8); ax.set_axisbelow(True)
f.tight_layout(); f.savefig(a.out / "headcount.png", dpi=220)
json.dump({"script": "build_dec09_headcount_figure.py", "input_sha256": hashlib.sha256(hc.read_bytes()).hexdigest(), "values_pct": [round(y, 2) for y in ys]},
          open(a.out / "headcount_manifest.json", "x"), indent=1)
