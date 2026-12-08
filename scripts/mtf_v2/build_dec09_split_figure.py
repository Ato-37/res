"""Slide 10 figure: how the TVBench videos of each task are divided, counted from the pinned split file (tvbench_split_v1.json).
Action Antonym dev = first 30 (head selection, skip_n=30 in the runners) + rest (method checks); Scene Transition uses the heads chosen on
Action Antonym, so its dev part is only for checks. Usage: build_dec09_split_figure.py --out NEW_DIR"""
import argparse, hashlib, json, os
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
split_p = Path(__file__).resolve().parent / "tvbench_split_v1.json"
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "font.size": 15})
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(split_p) == "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
s = json.loads(split_p.read_text())["tasks"]; SEL = 30
aa, st = s["Action Antonym"], s["Scene Transition"]
rows = [("動作", [("ヘッドを選ぶ", SEL), ("方法を確かめる", len(aa["dev"]) - SEL), ("最終評価", len(aa["test"]))]),
        ("場面", [("ヘッドを選ぶ", 0), ("方法を確かめる", len(st["dev"])), ("最終評価", len(st["test"]))])]
COL = {"ヘッドを選ぶ": "#D96B26", "方法を確かめる": "#8C949C", "最終評価": "#305E85"}
f, ax = plt.subplots(figsize=(9.6, 2.5))
for yi, (task, segs) in zip((1, 0), rows):
    left = 0
    for name, n in segs:
        if n == 0: continue
        ax.barh(yi, n, left=left, color=COL[name], height=.62, edgecolor="white", linewidth=2)
        ax.text(left + n / 2, yi, f"{n}本", ha="center", va="center", color="white", fontsize=15)
        left += n
ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows], fontsize=16)
for sp in ("top", "right", "bottom"): ax.spines[sp].set_visible(False)
ax.set_xticks([]); ax.set_xlim(0, max(sum(n for _, n in r[1]) for r in rows) + 2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=k) for k, c in COL.items()], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=14)
f.tight_layout(); f.savefig(a.out / "split.png", dpi=220); plt.close(f)
(a.out / "manifest.json").write_text(json.dumps({"split_sha256": sha(split_p), "selection_n": SEL, "script_sha256": sha(__file__),
    "matplotlib": matplotlib.__version__, "font_sha256": sha(a.font), "figure_sha256": sha(a.out / "split.png")}, indent=2))
print("ok")
