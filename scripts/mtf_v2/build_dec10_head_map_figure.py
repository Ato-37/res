"""Where the selected q2l heads sit (layers 16-25 x heads 1-32) and how large their individual restore effect was on the 30 ranking videos (Action Antonym dev, LOO file).
score = mean over the 30 videos of (d_restore_one - d_full) * sign(base_margin) (positive = restoring that single head returns confidence to the model's own answer); same formula as select_loo_conf.py.
Descriptive, ranking videos only. Usage: build_dec10_head_map_figure.py --loo ~/external/mtf_v2/outputs/loo_AA_q2l_20261129.jsonl --sel loo_select_AA_q2l_20261129.json --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--loo", type=Path, required=True); ap.add_argument("--sel", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False, "axes.spines.right": False, "font.size": 16})
NAVY, LG, INK = "#305E85", "#E3E7EB", "#1F1F1F"
D, full, base = {}, {}, {}
for line in a.loo.read_text().splitlines():
    r = json.loads(line)
    if "path" not in r: continue
    D[(r["video"], r["layer"], r["head"])] = r["d"]; full[r["video"]] = r["d_full"]; base[r["video"]] = r["base_margin"]
vids = sorted(full); heads = sorted({(l, h) for (_, l, h) in D}); assert len(vids) == 30 and len(heads) == 320
score = {h: float(np.mean([(D[(v, *h)] - full[v]) * np.sign(base[v]) for v in vids])) for h in heads}
top = [tuple(x) for x in json.loads(a.sel.read_text())["q2l:Action Antonym"]["top"]]; order = sorted(heads, key=lambda h: -score[h])
assert set(order[:10]) == set(top), "frozen top-10 differs from recomputed top-10"
layers = sorted({l for l, _ in heads})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.8, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
G = np.zeros((len(layers), 32))
for l, h in top: G[layers.index(l), h] = 1
ax.imshow(G, cmap=matplotlib.colors.ListedColormap([LG, NAVY]), aspect="auto", interpolation="nearest", extent=(0.5, 32.5, len(layers) + 0.5 - 0.5, 0.5 - 0.5 + 0))
ax.set_xlim(0.5, 32.5); ax.set_ylim(len(layers) - 0.5, -0.5); ax.set_xticks([1, 8, 16, 24, 32]); ax.set_yticks(range(len(layers))[::3]); ax.set_yticklabels([str(l + 1) for l in layers][::3])
ax.set_xlabel("ヘッド番号"); ax.set_ylabel("層"); ax.set_title("選んだ10個の位置", fontsize=16)
for s in ax.spines.values(): s.set_visible(False)
sc = [score[h] for h in order[:20]]
bx.bar(range(1, 21), sc, color=[NAVY] * 10 + ["#B8C2CC"] * 10, width=.7); bx.set_xticks([1, 10, 20]); bx.set_xlabel("順位"); bx.set_ylabel("1個戻した効果"); bx.set_title("順位ごとの効果", fontsize=16)
bx.set_yticks([0, 0.1]); bx.set_yticklabels(["0", "0.1"])
fig.tight_layout(); fig.savefig(a.out / "head_map.png", dpi=200)
json.dump({"script": "build_dec10_head_map_figure.py", "loo_sha256": hashlib.sha256(a.loo.read_bytes()).hexdigest(), "top10": [[l + 1, h + 1] for l, h in top], "top20_scores": [round(x, 4) for x in sc], "layers_of_top10": sorted(l + 1 for l, _ in top)}, open(a.out / "head_map_manifest.json", "x"), indent=1)
print([round(x, 3) for x in sc], sorted(l + 1 for l, _ in top))
