"""Slides 13-14 figures, recomputed from raw per-video outputs (answer = sign of the A-vs-B margin; agreement = same sign as normal).
  restore.png : slide 13, test set, q2l fully blocked / 10 random heads restored (mean of 10 sets) / selected 10 restored
  block.png   : slide 14, dev AA 156, nothing blocked except: whole q2l path / selected 10 only / 10 random only (mean of 10 sets)
Usage: build_dec09_restore_block_figures.py --outputs ~/external/mtf_v2/outputs --out NEW_DIR"""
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
                     "axes.spines.right": False, "font.size": 15})
NAVY, GRAY, LGRAY, INK = "#305E85", "#8C949C", "#D3D8DD", "#1F1F1F"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); inputs = {}

def rows(*names):
    out = {}
    for n in names:
        p = a.outputs / n; inputs[n] = sha(p)
        for line in p.read_text().splitlines()[1:]:
            if not line.strip(): continue
            r = json.loads(line); assert r["video"] not in out, "duplicate video"; out[r["video"]] = r
    return list(out.values())

def agree(R, key):  # percent of videos whose answer equals the normal answer
    return 100 * float(np.mean([(r["base_margin"] > 0) == (r["base_margin"] + r["d"][key] > 0) for r in R]))

def bars(ax, labels, vals, colors):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=.62)
    for yi, v in zip(y, vals): ax.text(v + 2.2, yi, f"{v:.1f}%" if 99 < v < 100 else f"{v:.0f}%", va="center", fontsize=16, color=INK, zorder=5, bbox=dict(fc="white", ec="none", pad=2.5, alpha=1))
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0, 112); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0%", "50%", "100%"])

# slide 13 (test)
T = {"Action Antonym": rows("heldout_20261203/q2l_AA.jsonl", "heldout_20261203/q2l_AA_resume20261204.jsonl"),
     "Scene Transition": rows("heldout_20261203/q2l_ST_resume20261204.jsonl")}
assert len(T["Action Antonym"]) == 134 and len(T["Scene Transition"]) == 86
plt.rcParams["font.size"] = 16  # same type size and height as slide 14 (more_tasks_agree.png)
f, axs = plt.subplots(1, 2, figsize=(8.9, 3.6), sharey=True); summ = {}
for ax, (task, R) in zip(axs, T.items()):
    v = [agree(R, "full"), agree(R, "restore_top10"), float(np.mean([agree(R, f"restore_lm{i}") for i in range(10)]))]
    summ[task] = v; bars(ax, ["全遮断", "有効ヘッド10個", "ランダム10個"], v, [LGRAY, NAVY, GRAY])
    ax.plot([50, 50], [-0.5, 2.38], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1); ax.text(50, 2.5, "偶然 50%", ha="center", va="bottom", fontsize=16, color=INK)
    ax.set_title(f"{task}\n（2択・{len(R)}本）", fontsize=16, pad=26)
axs[1].tick_params(labelleft=False)
for ax in axs: ax.set_xlabel("元の答えと一致する割合", fontsize=16); ax.set_ylim(-0.5, 2.95)
f.tight_layout(); f.savefig(a.out / "restore.png", dpi=220); plt.close(f)

plt.rcParams["font.size"] = 15
# slide 14 (dev AA 156)
K = rows("hc_knock_AA_q2l_20261130.jsonl"); assert len(K) == 156
v14 = [agree(K, "full"), agree(K, "block_top10"), float(np.mean([agree(K, f"block_lm{i}") for i in range(10)]))]
f, ax = plt.subplots(figsize=(9.6, 2.7))
bars(ax, ["経路全体を切る", "選んだ10個だけ切る", "無作為な10個だけ切る"], v14, [GRAY, NAVY, LGRAY]); ax.set_xlabel("元と同じ答えの割合", fontsize=14)
f.tight_layout(); f.savefig(a.out / "block.png", dpi=220); plt.close(f)

(a.out / "manifest.json").write_text(json.dumps({"inputs_sha256": inputs, "values_pct": {"restore": summ, "block": v14}, "script_sha256": sha(__file__),
    "matplotlib": matplotlib.__version__, "font_sha256": sha(a.font), "figures_sha256": {p: sha(a.out / p) for p in ("restore.png", "block.png")}},
    ensure_ascii=False, indent=2))
print(json.dumps({"restore": summ, "block": v14}, ensure_ascii=False))
