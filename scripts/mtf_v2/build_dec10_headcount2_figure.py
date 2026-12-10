"""Slide 12 (two panels): answer-agreement vs number of restored top-ranked heads, q2l, Action Antonym dev.
Left k=0..10: dev 156 videos (results/mtf_head_count_20261205.json). Right k=10..160: dev 78 videos x 2 option orders = 156 evaluations,
top-k restore and the mean of 2 layer-matched random sets (curve_q2l_20261202.jsonl, stage=curve rows). Descriptive only; different video sets, so the
10-head value differs slightly (96% vs 97%).
Usage: build_dec10_headcount2_figure.py --root ~/res_mtf_local --curve ~/external/mtf_v2/outputs/curve_q2l_20261202.jsonl --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); ap.add_argument("--curve", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False, "axes.spines.right": False, "font.size": 16})
NAVY, GRAY, LGRAY = "#305E85", "#8A949E", "#D3D8DD"
hc = a.root / "results/mtf_head_count_20261205.json"
rows = json.loads(hc.read_text())["rows"]; assert [r["k"] for r in rows] == list(range(11)) and all(r["n"] == 156 for r in rows)
xs = [r["k"] for r in rows]; ys = [100 * (1 - r["changed"] / r["n"]) for r in rows]
kn = Path(os.path.expanduser("~/external/mtf_v2/outputs/hc_knock_AA_q2l_20261130.jsonl"))
KL = [json.loads(x) for x in kn.read_text().splitlines() if x.strip()][1:]; assert len(KL) == 156
agree = lambda r, k: (r["base_margin"] > 0) == ((r["base_margin"] + r["d"][k]) > 0)
rand10 = 100 * sum(agree(r, f"restore_lm{j}") for r in KL for j in range(10)) / (156 * 10)  # mean of 10 layer-matched random sets at k=10
cur = [json.loads(x) for x in a.curve.read_text().splitlines() if x.strip()]
cv = [r for r in cur[1:] if r.get("stage") == "curve"]; assert [r["k"] for r in cv] == [10, 20, 40, 80, 160]
top = [100 * (1 - r["changed"]) for r in cv]; rnd = [100 * (1 - sum(c for _, c in r["random"]) / len(r["random"])) for r in cv]
f, (a1, a2) = plt.subplots(1, 2, figsize=(8.8, 3.3), sharey=True, gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.08})
a1.plot(xs, ys, "-", color=NAVY, lw=2.5); a1.scatter(xs, ys, color=NAVY, s=40, zorder=3)
for k, off, txt in ((0, (52, 12), "全遮断 60%"), (10, (-34, 14), "10個 96%")):
    a1.annotate(txt, (k, ys[k]), xytext=off, textcoords="offset points", ha="center", fontsize=16, color=NAVY)
a1.scatter([10], [rand10], color=GRAY, s=60, zorder=4); a1.annotate("ランダム10個 %.0f%%" % rand10, (10, rand10), xytext=(2, -60), textcoords="offset points", ha="right", fontsize=16, color="#4F5963", arrowprops=dict(arrowstyle="-", color="#8A949E", lw=1.2))
a1.set_xticks([0, 5, 10]); a1.set_xlim(-.6, 10.8); a1.set_title("1〜10個", fontsize=16, loc="left", pad=6)
px = range(5)
a2.plot(px, top, "-", color=NAVY, lw=2.5); a2.scatter(px, top, color=NAVY, s=40, zorder=3, label="有効ヘッド")
a2.plot(px, rnd, "-", color=GRAY, lw=2.5); a2.scatter(px, rnd, color=GRAY, s=40, zorder=3, label="ランダム")
a2.set_xticks(list(px)); a2.set_xticklabels(["10", "20", "40", "80", "160"]); a2.set_xlim(-.5, 4.5); a2.set_title("10〜160個", fontsize=16, loc="left", pad=6)
for ax in (a1, a2):
    ax.axhline(50, color="#1F1F1F", lw=1.1, ls=(0, (4, 3)), zorder=1); ax.grid(axis="y", color=LGRAY, lw=.8); ax.set_axisbelow(True)
a1.set_ylim(0, 118); a1.set_yticks([0, 50, 100]); a1.set_yticklabels(["0%", "50%", "100%"]); a1.set_ylabel("元の答えと一致する割合")
a1.text(-0.3, 47, "偶然 50%", ha="left", va="top", fontsize=16, color="#1F1F1F")
a2.text(2, 108, "有効ヘッド", color=NAVY, ha="center", fontsize=16); a2.text(2, 74, "ランダム", color="#4F5963", ha="center", fontsize=16)
f.subplots_adjust(left=0.15, right=0.99, top=0.88, bottom=0.27)
f.text(0.55, 0.01, "戻したヘッドの数（上位から）", ha="center", va="bottom", fontsize=16); f.savefig(a.out / "headcount2.png", dpi=220)
json.dump({"script": "build_dec10_headcount2_figure.py", "inputs_sha256": {"head_count": hashlib.sha256(hc.read_bytes()).hexdigest(), "curve": hashlib.sha256(a.curve.read_bytes()).hexdigest()},
           "left_pct": [round(y, 2) for y in ys], "left_random10_pct": round(rand10, 2), "right_top_pct": [round(y, 2) for y in top], "right_random_mean_pct": [round(y, 2) for y in rnd]}, open(a.out / "headcount2_manifest.json", "x"), indent=1)
