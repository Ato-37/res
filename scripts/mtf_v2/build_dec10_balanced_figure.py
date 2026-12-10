"""Balanced-N figures/table: every task is evaluated on the same number of videos N (default 147 = Object Count, the smallest pool).
Pools: held-out test videos + extra dev videos 31+ (disjoint; the frozen Action-Antonym top-10 heads were selected on Action Antonym dev only, so neither set was used for selection;
Action Antonym: test 134 + dev 156 (dev videos 31+, i.e. not the 30 used to rank heads); Scene Transition: test 86 + all 99 dev; Object Count: test 87 + all 60 dev;
the first 30 dev videos of AS/MD/OC were used only for the pooled-head P10 selection, never for the frozen AA10). For pools larger than N, N videos are drawn without replacement with a fixed seed (decided before looking at the subsample results).
Agreement = same answer as the original (no-intervention) answer. Wilson 95% CIs. Usage: build_dec10_balanced_figure.py --outputs ~/external/mtf_v2/outputs --out NEW_DIR [--n 117 --seed 20261210]"""
import argparse, hashlib, json, math, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--outputs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--n", type=int, default=147); ap.add_argument("--seed", type=int, default=20261210); ap.add_argument("--skip_st", action="store_true", help="smoke only: omit Scene Transition")
ap.add_argument("--font", type=Path, default=Path("/mnt/c/Windows/Fonts/meiryo.ttc")); a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False); os.environ["MPLCONFIGDIR"] = str(a.out / "mpl-cache")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font))
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(a.font)).get_name(), "axes.spines.top": False, "axes.spines.right": False, "font.size": 16})
NAVY, GRAY, LGRAY, INK = "#305E85", "#8C949C", "#D3D8DD", "#1F1F1F"
O = a.outputs; H = O / "heldout_20261203"; M = O / "more_tasks_20261208"; X = O / "extra_cohort_20261210"
# (task, n options, fmt, {path: [files]})
SRC = {
 "Action Antonym": (2, "knock", {"q2l": [H / "q2l_AA.jsonl", H / "q2l_AA_resume20261204.jsonl", O / "hc_knock_AA_q2l_20261130.jsonl"], "v2q": [H / "v2q_AA_resume20261204.jsonl", O / "hc_knock_AA_v2q_20261130_merged.jsonl"]}),
 "Scene Transition": (2, "knock", {"q2l": [H / "q2l_ST_resume20261204.jsonl", X / "dev_ST_all99_q2l.jsonl"], "v2q": [H / "v2q_ST_resume20261204.jsonl", X / "dev_ST_all99_v2q.jsonl", X / "dev_ST_all99_v2q_part2.jsonl"]}),
 "Action Sequence": (2, "mc", {p: [M / "test_AS.jsonl", X / "dev31_AS.jsonl"] for p in ("q2l", "v2q")}),
 "Moving Direction": (4, "mc", {p: [M / "test_MD.jsonl", M / "test_MD_resume_20261209.jsonl", X / "dev31_MD.jsonl"] for p in ("q2l", "v2q")}),
 "Object Count": (4, "mc", {p: [M / "test_OC.jsonl", M / "test_OC_resume_20261209.jsonl", X / "dev31_OC.jsonl", X / "dev1_30_OC.jsonl"] for p in ("q2l", "v2q")})}
if a.skip_st: SRC.pop("Scene Transition")
inputs = {}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]
def load(files):
    out = {}
    for f in files:
        inputs[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        for line in f.read_text().splitlines()[1:]:
            if line.strip():
                r = json.loads(line); assert r["video"] not in out, "duplicate/overlapping video"; out[r["video"]] = r
    return out
def vec(R, fmt, path, key):
    if fmt == "knock": return np.array([(r["base_margin"] > 0) == (r["base_margin"] + r["d"][key] > 0) for r in R], float)
    return np.array([r["fmt"]["mc"]["cells"][path][key]["top1"] == r["fmt"]["mc"]["normal"]["top1"] for r in R], float)
stats = {}
for t, (nc, fmt, files) in SRC.items():
    stats[t] = {"n_options": nc}
    for path, fl in files.items():
        pool = load(fl); vids = sorted(pool)
        sel = vids if len(vids) <= a.n else sorted(np.random.RandomState(a.seed).permutation(vids)[:a.n].tolist())
        assert len(sel) == a.n, (t, path, len(sel))
        R = [pool[v] for v in sel]; f, t10 = vec(R, fmt, path, "full"), vec(R, fmt, path, "restore_top10")
        rnd = float(np.mean([vec(R, fmt, path, f"restore_lm{i}").mean() for i in range(10)]))
        stats[t][path] = {"pool": len(vids), "n": len(R), "full": 100 * f.mean(), "top10": 100 * t10.mean(), "rand": 100 * rnd, "ci_full": wilson(int(f.sum()), len(R)), "ci_top10": wilson(int(t10.sum()), len(R)),
                          "top10_only_gain": int(((t10 == 1) & (f == 0)).sum()), "top10_only_loss": int(((t10 == 0) & (f == 1)).sum())}
labels = ["全遮断", "有効ヘッド10個", "ランダム10個"]; cols = [LGRAY, NAVY, GRAY]
def fig(tasks, path, name, w):
    fg, axes = plt.subplots(1, len(tasks), figsize=(w, 3.7 if len(tasks) == 3 else 3.6), sharex=True); axes = np.atleast_1d(axes)
    for k, (ax, t) in enumerate(zip(axes, tasks)):
        s = stats[t][path]; v = [s["full"], s["top10"], s["rand"]]; y = np.arange(3)[::-1]; ax.barh(y, v, color=cols, height=.62)
        cis = [s["ci_full"], s["ci_top10"], None]  # Wilson 95% CI (video = unit) for the full-block and restored bars; the random bar is a mean of 10 sets
        for yi, x, ci in zip(y, v, cis):
            if ci: ax.plot(ci, [yi, yi], color=INK, lw=1.6, zorder=4, solid_capstyle="butt"); ax.plot([ci[0]] * 2, [yi - .12, yi + .12], color=INK, lw=1.6, zorder=4); ax.plot([ci[1]] * 2, [yi - .12, yi + .12], color=INK, lw=1.6, zorder=4)
            ax.text((ci[1] if ci else x) + 3, yi, f"{x:.0f}%", va="center", fontsize=16, color=INK, zorder=5, bbox=dict(fc="white", ec="none", pad=2.5))
        ax.set_yticks(y); ax.set_yticklabels(labels if k == 0 else [""] * 3); ax.set_xlim(0, 130); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0%", "50%", "100%"])
        nc = stats[t]["n_options"]; ax.set_title(f"{t}\n（{nc}択・{s['n']}本）", fontsize=16, pad=26); ch = 100 / nc; ax.set_ylim(-0.5, 2.95)
        ax.plot([ch, ch], [-0.5, 2.38], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1); ax.text(ch, 2.5, f"偶然 {ch:.0f}%", ha="center", va="bottom", fontsize=16, color=INK)
    fg.supxlabel("元の答えと一致する割合（線は95%区間）", fontsize=16); fg.tight_layout(); fg.savefig(a.out / name, dpi=200); plt.close(fg)
fig([t for t in ("Action Antonym", "Scene Transition", "Action Sequence") if t in stats], "q2l", "balanced_q2l_2choice.png", 9.3)  # one page per number of options (same chance level)
fig(["Moving Direction", "Object Count"], "q2l", "balanced_q2l_4choice.png", 8.9)
json.dump({"script": "build_dec10_balanced_figure.py", "n": a.n, "seed": a.seed, "inputs_sha256": inputs, "stats": stats}, open(a.out / "balanced_manifest.json", "x"), indent=1, ensure_ascii=False)
for t, s in stats.items(): print(t, {p: (s[p]["pool"], s[p]["n"], round(s[p]["full"]), round(s[p]["top10"]), round(s[p]["rand"])) for p in ("q2l", "v2q")})
