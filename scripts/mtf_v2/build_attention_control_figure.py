"""Plot the frozen four-cell attention-control contrast from a validated summary.

This script does not read per-video records or select heads. The input is the
validated, privacy-safe output of analyze_attention_control.py.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--font", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.summary.read_text())
    labels = ("q2l-AA", "q2l-ST", "v2q-AA", "v2q-ST")
    assert data["schema"] == "attention_control_v1"
    assert set(data["cells"]) == set(labels)
    assert [data["cells"][k]["n"] for k in labels] == [134, 86, 134, 86]
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(args.out / "mpl-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(str(args.font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(args.font)).get_name(),
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False})
    names = ["質問→末尾　動作", "質問→末尾　場面", "動画→質問　動作", "動画→質問　場面"]
    y = [3, 2, 1, 0]
    values = [data["cells"][k]["contrast_attn_minus_top10_nat"] for k in labels]
    ci = [data["cells"][k]["bootstrap95"] for k in labels]
    fig, ax = plt.subplots(figsize=(11.7, 4.5))
    for yi, v, (lo, hi) in zip(y, values, ci):
        ax.plot([lo, hi], [yi, yi], color="#65727D", lw=3, solid_capstyle="round")
        ax.plot(v, yi, "o", color="#2F5D8A", markersize=11)
        ax.annotate(f"+{v:.2f}", (v, yi), xytext=(0, 13),
                    textcoords="offset points", ha="center", va="bottom", fontsize=18)
    ax.axvline(0, color="#343A40", lw=1.7)
    ax.set_yticks(y, names, fontsize=25)
    ax.set_xlim(min(-0.32, min(lo for lo, _ in ci) - .14), max(1.9, max(hi for _, hi in ci) + .14))
    ax.set_xticks([0, .5, 1, 1.5] if ax.get_xlim()[1] < 2.2 else [0, 1, 2])
    ax.tick_params(axis="x", labelsize=21)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("対照のずれ − 選抜10個のずれ（nat）", fontsize=23)
    ax.set_ylim(-.5, 3.5)
    fig.subplots_adjust(left=.35, right=.98, top=.99, bottom=.23)
    image = args.out / "attention_control_four_cells.png"
    fig.savefig(image, dpi=180, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)
    manifest = {"summary_sha256": hashlib.sha256(args.summary.read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "font_sha256": hashlib.sha256(args.font.read_bytes()).hexdigest(),
                "figure_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                "matplotlib": matplotlib.__version__, "cells": list(labels)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
