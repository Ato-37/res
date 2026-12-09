"""Appendix slide: restore-top10 agreement (q2l) split by the normal answer's top1-top2 gap (nat), for AS / MD / OC test sets.
Descriptive, post-hoc split (bins 0.3 / 1.0 nat fixed here, not tuned). Input: more_tasks outputs (private, not committed); output: aggregate counts only.
Usage: build_dec09_md_confidence_figure.py --src ~/external/mtf_v2/outputs/more_tasks_20261208 --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--src", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False, "axes.spines.right": False, "font.size": 15})
sets = {"動作の順序": ["test_AS.jsonl"], "移動方向": ["test_MD.jsonl", "test_MD_resume_20261209.jsonl"], "物体の数え上げ": ["test_OC.jsonl", "test_OC_resume_20261209.jsonl"]}
bins = [(0, .3, "差が小さい\n(0.3未満)"), (.3, 1, "中くらい\n(0.3〜1)"), (1, 1e9, "差が大きい\n(1以上)")]
colors = {"動作の順序": "#9DB4C9", "移動方向": "#305E85", "物体の数え上げ": "#6B8BA8"}
res = {}; hashes = {}
for name, fs in sets.items():
    rows = []
    for f in fs:
        L = (a.src / f).read_text().strip().split("\n"); rows += [json.loads(l)["fmt"]["mc"] for l in L[1:]]; hashes[f] = hashlib.sha256((a.src / f).read_bytes()).hexdigest()
    res[name] = []
    for lo, hi, _ in bins:
        s = [x for x in rows if lo <= x["gap12"] < hi]
        res[name].append((len(s), 100 * sum(x["cells"]["q2l"]["restore_top10"]["top1"] == x["normal"]["top1"] for x in s) / len(s)))
f, ax = plt.subplots(figsize=(9.6, 3.9)); w = .2
for j, (name, v) in enumerate(res.items()):
    xs = [i + (j - 1) * (w + .04) for i in range(3)]
    ax.bar(xs, [p for _, p in v], w, color=colors[name], label=name)
    for x, (n, p) in zip(xs, v): ax.text(x, p + 2, f"{p:.0f}%", ha="center", fontsize=13); ax.text(x, 3, f"n={n}", ha="center", fontsize=11, color="white" if name != "動作の順序" else "#1f1f1f")
ax.set_xticks(range(3)); ax.set_xticklabels([b[2] for b in bins]); ax.set_ylim(0, 118); ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0%", "50%", "100%"])
ax.set_ylabel("10個を戻して\n元と同じ答えの割合"); ax.set_xlabel("通常時の答え：1位と2位の確率の差（nat）"); ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=16, handlelength=1.8, handleheight=1.2, columnspacing=1.6); ax.grid(axis="y", color="#D3D8DD", lw=.8); ax.set_axisbelow(True)
f.tight_layout(); f.savefig(a.out / "md_conf.png", dpi=220)
json.dump({"script": "build_dec09_md_confidence_figure.py", "bins_nat": [[0, .3], [.3, 1], [1, None]], "counts_and_pct": {k: [[n, round(p, 1)] for n, p in v] for k, v in res.items()}, "input_sha256": hashes}, open(a.out / "md_conf_manifest.json", "x"), indent=1)
print(res)
