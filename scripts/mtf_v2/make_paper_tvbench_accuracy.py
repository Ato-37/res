"""Plot Map the Flow Table 3's LLaVA-NeXT-7B-Video-FT TVBench result."""

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(str(a.font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(a.font)).get_name()
    # Kim et al., Map the Flow (ICLR 2026), Table 3, TVBench column.
    labels = ["全接続", "有効経路", "無作為"]
    values = [51.5, 51.2, 40.1]
    fig, ax = plt.subplots(figsize=(10.2, 4.2))
    ys = [2, 1, 0]
    ax.barh(ys, values, height=.5, color=["#A8ADB3", "#315F85", "#A8ADB3"])
    ax.set_yticks(ys, labels, fontsize=21)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 61)
    ax.set_ylim(-.5, 2.55)
    ax.set_xticks([0, 20, 40, 60])
    ax.tick_params(axis="x", labelsize=16, length=0, pad=7)
    ax.set_xlabel("TVBench 5タスクの正解率（%）", fontsize=18, labelpad=7)
    for y, value in zip(ys, values):
        ax.text(value + .9, y, f"{value:.1f}%", fontsize=23, va="center", color="#25292D")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#B9BEC2")
    fig.subplots_adjust(left=.24, right=.94, top=.96, bottom=.21)
    fig.savefig(a.out, dpi=180, bbox_inches="tight", pad_inches=.08, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
