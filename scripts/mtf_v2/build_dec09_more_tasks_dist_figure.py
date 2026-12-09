"""Per-video distribution of the output change on the three held-out TVBench tasks (AS/MD/OC test, multiple choice).
Value per video = |log p(model normal top-1 answer) under the condition - log p(target) normally| (nat), for: path fully cut,
path cut + 10 random heads restored (mean over the 10 random sets), path cut + the fixed top-10 heads restored.
Rows: q2l, v2q. Inputs: ~/external/mtf_v2/outputs/more_tasks_20261208/test_*.jsonl (shards comma-joined, duplicates rejected).
Usage: build_dec09_more_tasks_dist_figure.py --outputs ~/external/mtf_v2/outputs/more_tasks_20261208 --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--outputs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 13})
NAVY, GRAY, LGRAY, INK, GRID = "#305E85", "#8C949C", "#B9C0C7", "#1F1F1F", "#E6E9EC"
TASKS = [("動作の順序", ["test_AS.jsonl"]), ("移動方向", ["test_MD.jsonl", "test_MD_resume_20261209.jsonl"]),
         ("物体の数え上げ", ["test_OC.jsonl", "test_OC_resume_20261209.jsonl"])]
PATHS = [("q2l", "質問→末尾"), ("v2q", "動画→質問")]
CONDS = ["経路を切る", "無作為10個\nを戻す", "選んだ10個\nを戻す"]; COLS = [GRAY, LGRAY, NAVY]
inputs, stats = {}, {}

def load(names):
    out = {}
    for n in names:
        p = a.outputs / n; inputs[n] = hashlib.sha256(p.read_bytes()).hexdigest()
        for line in p.read_text().splitlines()[1:]:
            if line.strip():
                r = json.loads(line); assert r["video"] not in out, "duplicate video"; out[r["video"]] = r
    return list(out.values())

def vals(R, path):
    res = []
    for r in R:
        f = r["fmt"]["mc"]; b = f["normal"]["lpt"]; c = f["cells"][path]; d = lambda k: abs(c[k]["lpt"] - b)
        res.append([d("full"), np.mean([d(f"restore_lm{i}") for i in range(10)]), d("restore_top10")])
    return np.array(res)

data = {t: load(fs) for t, fs in TASKS}
YMAX = 3.0
fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharey=True)
rng = np.random.default_rng(0)
for i, (path, pname) in enumerate(PATHS):
    for j, (t, _) in enumerate(TASKS):
        ax = axes[i, j]; V = vals(data[t], path); n = len(V); clipped = 0
        for k in range(3):
            y = V[:, k]; over = y > YMAX; clipped += int(over.sum())
            x = k + rng.uniform(-.22, .22, n)
            ax.scatter(x[~over], y[~over], s=9, color=COLS[k], alpha=.55, linewidths=0)
            ax.scatter(x[over], np.full(over.sum(), YMAX), s=14, marker="^", color=COLS[k], linewidths=0)
            med = float(np.median(y)); ax.plot([k - .3, k + .3], [med, med], color=INK, lw=2.2)
            ax.text(k + .33, min(max(med, .09), YMAX), f"{med:.2f}", va="center", fontsize=11, color=INK)
        rec = 1 - V[:, 2].sum() / V[:, 0].sum()
        stats[f"{path}/{t}"] = {"n": n, "median": np.median(V, 0).round(4).tolist(), "mean": V.mean(0).round(4).tolist(),
                                "recovery_top10": round(float(rec), 4), "clipped_above_ymax": clipped}
        ax.set_title(f"{pname}・{t}（{n}本）", fontsize=13)
        ax.set_xticks(range(3)); ax.set_xticklabels(CONDS if i == 1 else [""] * 3, fontsize=11)
        ax.set_ylim(0, YMAX * 1.04); ax.set_xlim(-.5, 2.75); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[i, 0].set_ylabel("元の答えの確率の変化（nat）")
fig.text(.01, .005, f"点＝動画1本、横線＝中央値。{YMAX:.0f} nat を超える点は上端に▲で表示。無作為は10組の平均。TVBench test、多肢選択、LLaVA-NeXT-7B-Video-FT。",
         fontsize=10, color=INK)
fig.tight_layout(rect=(0, .03, 1, 1))
fig.savefig(a.out / "more_tasks_dist.png", dpi=200)
json.dump({"script": "build_dec09_more_tasks_dist_figure.py", "inputs_sha256": inputs, "ymax": YMAX, "stats": stats},
          open(a.out / "more_tasks_dist_manifest.json", "x"), indent=1, ensure_ascii=False)
print(json.dumps(stats, ensure_ascii=False, indent=0))
