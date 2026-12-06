"""Make beginner-facing thesis figures from frozen Map the Flow results.

Reads local per-video heldout records only to aggregate response-change counts.
No video identifiers or response text are written to output. Never use figures
from this script as new confirmatory analyses; they visualize existing results.
"""
import argparse
import glob
import hashlib
import json
import math
import os
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(directory, task, task_name, split_sha):
    files = sorted(glob.glob(str(directory / f"q2l_{task}*.jsonl")))
    if not files:
        raise ValueError(f"no q2l {task} input")
    rows = {}
    selected_heads = None
    for file in files:
        metadata = 0
        for line in Path(file).open():
            row = json.loads(line)
            if "video" not in row:
                if set(row) != {"meta"}:
                    raise ValueError(f"unexpected non-video record in {task}")
                meta = row["meta"]
                if (meta.get("task") != task_name or meta.get("split_sha256") != split_sha
                        or meta.get("readout") != "fp32_lm_head" or meta.get("mode") != "knock"
                        or not isinstance(meta.get("top"), list) or len(meta["top"]) != 10):
                    raise ValueError(f"metadata mismatch in {task}")
                if selected_heads is not None and meta["top"] != selected_heads:
                    raise ValueError(f"selected heads mismatch in {task}")
                selected_heads = meta["top"]
                metadata += 1
                continue
            key = row["video"]
            if key in rows:
                raise ValueError(f"duplicate video in {task}")
            if not isinstance(row.get("d"), dict) or not math.isfinite(row.get("base_margin", math.nan)):
                raise ValueError(f"invalid score in {task}")
            for condition in ("full", "restore_top10", *(f"restore_lm{i}" for i in range(10))):
                if not math.isfinite(row["d"].get(condition, math.nan)):
                    raise ValueError(f"invalid condition in {task}")
            rows[key] = row
        if metadata != 1:
            raise ValueError(f"expected one metadata record in {task}")
    return rows, {Path(f).name: sha256(f) for f in files}, selected_heads


def changed(row, key):
    before = row["base_margin"]
    after = before + row["d"][key]
    if before == 0 or after == 0:
        raise ValueError("exact response tie")
    return (before > 0) != (after > 0)


def heldout_counts(directory, split, split_sha):
    out, hashes = {}, {}
    selected_heads = None
    for task, name in (("AA", "Action Antonym"), ("ST", "Scene Transition")):
        rows, files, top = load_rows(directory, task, name, split_sha)
        if selected_heads is not None and top != selected_heads:
            raise ValueError("selected heads mismatch across tasks")
        selected_heads = top
        if set(rows) != set(split["tasks"][name]["test"]):
            raise ValueError(f"{task} differs from frozen test")
        n = len(rows)
        full = sum(changed(r, "full") for r in rows.values())
        top = sum(changed(r, "restore_top10") for r in rows.values())
        random = [sum(changed(r, f"restore_lm{i}") for r in rows.values()) for i in range(10)]
        out[task] = {"n": n, "full": full, "restore_top10": top,
                     "random_restore10_counts": random,
                     "random_restore10_mean": sum(random) / len(random)}
        hashes.update(files)
    assert out["AA"] == {"n": 134, "full": 49, "restore_top10": 7,
                          "random_restore10_counts": [49, 49, 49, 49, 49, 48, 49, 49, 49, 49],
                          "random_restore10_mean": 48.9}
    assert out["ST"] == {"n": 86, "full": 27, "restore_top10": 10,
                          "random_restore10_counts": [27] * 10,
                          "random_restore10_mean": 27.0}
    return out, hashes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--headcount", type=Path, required=True)
    ap.add_argument("--headcount-audit", type=Path, required=True)
    ap.add_argument("--attention-summary", type=Path, required=True)
    ap.add_argument("--position-summary", type=Path, required=True)
    ap.add_argument("--font", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(a.out / "mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    font_manager.fontManager.addfont(str(a.font))
    family = font_manager.FontProperties(fname=str(a.font)).get_name()
    plt.rcParams.update({"font.family": family, "savefig.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False})
    BLUE, GRAY, DARK = "#2F5D8A", "#A8ADB3", "#25292D"

    split = json.loads(a.split.read_text())
    heldout, raw_hashes = heldout_counts(a.heldout_dir, split, sha256(a.split))
    hc = json.loads(a.headcount.read_text())
    audit = json.loads(a.headcount_audit.read_text())
    assert hc["rows"][0]["changed"] == 62 and hc["rows"][-1]["changed"] == 6
    assert audit["old_block_top10_changed_count"] == 62
    assert audit["old_block_random10_changed_count_summary"]["mean_changed_videos"] == .7
    attention = json.loads(a.attention_summary.read_text())["cells"]
    assert attention["v2q-AA"]["answers_changed"]["full"] == 40
    assert attention["v2q-AA"]["answers_changed"]["restore_top10"] == 25
    pos = json.loads(a.position_summary.read_text())
    second = [sum(pos["second_choice_counts"][k].values()) for k in
              ("none", "q2l_full", "q2l_restore10")]
    assert second == [29, 46, 30]

    # Method: draw only the three operations needed to understand the experiment.
    fig, ax = plt.subplots(figsize=(12.8, 3.3))
    ax.set_xlim(0, 12.8); ax.set_ylim(0, 3.3); ax.axis("off")
    boxes = [(0.15, "通常", "接続を使う"), (4.48, "経路を遮断", "マスクで重み0"),
             (8.8, "10個を戻す", "選抜と無作為を比較")]
    for x, top, bottom in boxes:
        ax.add_patch(FancyBboxPatch((x, .58), 3.65, 2.05, boxstyle="round,pad=0.05,rounding_size=0.13",
                                    linewidth=1.7, edgecolor=BLUE if x == 8.8 else GRAY,
                                    facecolor="#F4F7FA" if x == 8.8 else "#F7F7F7"))
        ax.text(x + 1.825, 1.9, top, fontsize=25, color=DARK, ha="center", va="center")
        ax.text(x + 1.825, 1.2, bottom, fontsize=19, color=DARK, ha="center", va="center")
    for x in (3.85, 8.18):
        ax.add_patch(FancyArrowPatch((x, 1.6), (x + .52, 1.6), arrowstyle="-|>",
                                     mutation_scale=24, linewidth=2.1, color=BLUE))
    fig.savefig(a.out / "method.png", dpi=180, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)

    # Necessity diagnostic: selected 10 alone and full-path block affect the same count.
    fig, ax = plt.subplots(figsize=(12.8, 3.5))
    labels = ["全経路を遮断", "選抜10個だけ遮断", "無作為10個だけ遮断"]
    vals = [62, 62, .7]
    y = [2, 1, 0]
    ax.barh(y, vals, height=.52, color=[GRAY, BLUE, GRAY])
    ax.set_xlim(0, 72); ax.set_ylim(-.55, 2.55)
    ax.set_yticks(y, labels, fontsize=22); ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 20, 40, 60]); ax.tick_params(axis="x", labelsize=17)
    ax.set_xlabel("通常と答えが変わった動画数（156本中）", fontsize=20)
    for yy, value in zip(y, vals):
        ax.text(value + 1.1, yy, "0.7本（10組平均）" if value < 1 else f"{int(value)}本",
                fontsize=24, va="center", color=DARK)
    fig.subplots_adjust(left=.31, right=.96, top=.96, bottom=.25)
    fig.savefig(a.out / "block_selected10.png", dpi=180, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)

    # Main outcome, with task headings separated from first bars.
    fig, ax = plt.subplots(figsize=(12.8, 4.5))
    positions = [6, 5, 4, 2, 1, 0]
    values = []
    for task in ("AA", "ST"):
        d = heldout[task]; n = d["n"]
        values += [d["full"] / n * 100, d["random_restore10_mean"] / n * 100,
                   d["restore_top10"] / n * 100]
    ax.barh(positions, values, height=.48, color=[GRAY, GRAY, BLUE] * 2)
    ax.set_yticks(positions, ["全遮断", "無作為10を戻す", "選抜10を戻す"] * 2, fontsize=18)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 46); ax.set_ylim(-.7, 7.25)
    ax.set_xticks([0, 10, 20, 30, 40]); ax.tick_params(axis="x", labelsize=15)
    ax.text(0, 6.68, "動作 134本", fontsize=22, color=DARK, va="center")
    ax.text(0, 2.68, "場面 86本", fontsize=22, color=DARK, va="center")
    for yy, value in zip(positions, values):
        ax.text(value + .7, yy, f"{value:.1f}%", va="center", fontsize=20, color=DARK)
    ax.set_xlabel("通常と違う回答になった割合（%）", fontsize=18)
    fig.subplots_adjust(left=.22, right=.96, top=.98, bottom=.16)
    fig.savefig(a.out / "q2l_restoration.png", dpi=180, bbox_inches="tight", pad_inches=.1)
    plt.close(fig)

    # Two concise limitations on one image; task/cohort names are explicit.
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.6))
    ax = axes[0]
    ax.barh([1, 0], [40 / 134 * 100, 25 / 134 * 100], height=.5, color=[GRAY, BLUE])
    ax.set_yticks([1, 0], ["全遮断", "10個を戻す"], fontsize=18)
    ax.set_xlim(0, 37); ax.set_xticks([0, 10, 20, 30]); ax.tick_params(axis="both",labelsize=16,length=0)
    ax.set_title("動画→質問：回答の違いが残る\n動作134本", fontsize=20, pad=21)
    for y, v in ((1, 40 / 134 * 100), (0, 25 / 134 * 100)):
        ax.text(v + .7, y, f"{v:.1f}%", va="center", fontsize=21)
    ax.set_xlabel("通常と違う回答（%）", fontsize=17)
    ax = axes[1]
    ax.barh([2, 1, 0], second, height=.45, color=[GRAY, GRAY, BLUE])
    ax.set_yticks([2, 1, 0], ["通常", "全遮断", "10個を戻す"], fontsize=18)
    ax.set_xlim(0, 55); ax.set_xticks([0, 20, 40]); ax.tick_params(axis="both",labelsize=16,length=0)
    ax.set_title("質問→末尾：2番目への偏り\n開発12本×4通り", fontsize=20, pad=21)
    for y, v in zip([2, 1, 0], second):
        ax.text(v + 1, y, f"{v}/48", va="center", fontsize=21)
    ax.set_xlabel("2番目を選んだ回数", fontsize=17)
    fig.subplots_adjust(left=.13, right=.98, top=.72, bottom=.20, wspace=.35)
    fig.savefig(a.out / "two_limits.png", dpi=180, bbox_inches="tight", pad_inches=.1)
    plt.close(fig)

    figures = {p.name: sha256(p) for p in a.out.glob("*.png")}
    summary = {"date": "2026-12-07", "scope": "existing results visualized; no new inference",
               "input_sha256": {"split": sha256(a.split), "headcount": sha256(a.headcount),
                                "headcount_audit": sha256(a.headcount_audit),
                                "attention": sha256(a.attention_summary),
                                "position": sha256(a.position_summary), "font": sha256(a.font)},
               "local_raw_sha256": raw_hashes, "heldout_answer_changes": heldout,
               "head_only_changes": {"full": 62, "selected10": 62, "random10_mean": .7,
                                     "n": 156},
               "position_second_choice": {"normal": 29, "full": 46, "restore10": 30,
                                          "n_presentations": 48},
               "figure_sha256": figures, "script_sha256": sha256(__file__),
               "matplotlib": matplotlib.__version__}
    (a.out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
