"""Slide 8: effective-pathway pruning, TVBench 5 tasks pooled: prior work (Kim et al., Table 3, 7B: 51.5/51.2/40.1, literature values) vs our reproduction
(accuracy recomputed from the saved per-question outputs; same-sized random control). Usage: build_dec09_repro_figure.py --src ~/external/outputs/pooled_5task_pruning_20261110 --out NEW_DIR"""
import argparse, glob, hashlib, json, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--src", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False, "axes.spines.right": False, "font.size": 16})
files = sorted(glob.glob(str(a.src / "effective-pathway-7b/m/jsons/*.json"))); rfiles = sorted(glob.glob(str(a.src / "random/m/jsons/*.json")))
assert [os.path.basename(f) for f in files] == [os.path.basename(f) for f in rfiles] and len(files) == 5
full = eff = rnd = n = 0; hashes = {}
for f, g in zip(files, rfiles):
    A, B = json.load(open(f)), json.load(open(g)); assert [x["data_id"] for x in A] == [x["data_id"] for x in B]
    for x, y in zip(A, B):
        n += 1; full += x["base_answer"] == x["gt"]; eff += x["new_answer"] == x["gt"]; rnd += y["new_answer"] == y["gt"]
    hashes[os.path.basename(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
ours = [100 * full / n, 100 * eff / n, 100 * rnd / n]; paper = [51.5, 51.2, 40.1]
f, ax = plt.subplots(figsize=(8.4, 3.0)); w = .26; xs = range(3)
b1 = ax.bar([x - w / 2 - .02 for x in xs], paper, w, color="#9DB4C9", label="先行研究の正答率")
b2 = ax.bar([x + w / 2 + .02 for x in xs], ours, w, color="#305E85", label=f"再現（{n}問）")
for bars, vals in ((b1, paper), (b2, ours)):
    for r, v in zip(bars, vals): ax.text(r.get_x() + r.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=16)
ax.set_xticks(list(xs)); ax.set_xticklabels(["全接続", "有効経路（42%）", "ランダム（同じ割合）"]); ax.set_ylim(0, 72); ax.set_yticks([0, 25, 50]); ax.set_yticklabels(["0%", "25%", "50%"])
ax.set_ylabel("正答率", fontsize=16); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=16, handlelength=1.8, handleheight=1.2, columnspacing=2.0); ax.grid(axis="y", color="#D3D8DD", lw=.8); ax.set_axisbelow(True)
f.tight_layout(); f.savefig(a.out / "repro.png", dpi=220)
json.dump({"script": "build_dec09_repro_figure.py", "n": n, "ours_pct": [round(v, 2) for v in ours], "paper_pct_literature": paper, "input_sha256": hashes}, open(a.out / "repro_manifest.json", "x"), indent=1)
print(n, ours)
