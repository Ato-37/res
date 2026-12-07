"""Render the fixed heldout answer-change counts for the thesis slides."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(str(args.font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(args.font)).get_name()
    data = json.loads(args.manifest.read_text())["heldout_answer_changes"]
    assert data["AA"] == {"n": 134, "full": 49, "restore_top10": 7,
                           "random_restore10_counts": [49, 49, 49, 49, 49, 48, 49, 49, 49, 49],
                           "random_restore10_mean": 48.9}
    assert data["ST"] == {"n": 86, "full": 27, "restore_top10": 10,
                           "random_restore10_counts": [27] * 10,
                           "random_restore10_mean": 27.0}

    fig, axes = plt.subplots(2, 1, figsize=(12.8, 4.5), sharex=True)
    for ax, task, label in zip(axes, ("AA", "ST"), ("動作", "場面")):
        d = data[task]
        values = [d["full"] / d["n"] * 100,
                  d["random_restore10_mean"] / d["n"] * 100,
                  d["restore_top10"] / d["n"] * 100]
        ys = [2, 1, 0]
        ax.barh(ys, values, height=.53, color=["#A8ADB3", "#A8ADB3", "#2F5D8A"])
        ax.set_xlim(0, 46)
        ax.set_ylim(-.55, 2.65)
        ax.set_yticks(ys, ["全遮断", "無作為10個", "選抜10個"], fontsize=19)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{label} {d['n']}本", loc="left", fontsize=22, pad=10)
        for y, v in zip(ys, values):
            ax.text(v + .8, y, f"{v:.1f}%", va="center", fontsize=20, color="#25292D")
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#B9BEC2")
    axes[0].tick_params(axis="x", bottom=False, labelbottom=False)
    axes[1].set_xticks([0, 20, 40])
    axes[1].tick_params(axis="x", labelsize=16, length=0, pad=8)
    axes[1].set_xlabel("通常と異なる回答の割合（%）", fontsize=19, labelpad=8)
    fig.subplots_adjust(left=.23, right=.93, top=.91, bottom=.18, hspace=.57)
    fig.savefig(args.out, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
