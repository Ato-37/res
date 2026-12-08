"""Render the main thesis deck's charts with one visual grammar.

Only frozen published aggregates are read.  This does not re-analyse experiments.
The original-paper values on slides 6-7 are attributed to Map the Flow,
Appendix H/Table E and Table 3 respectively.
"""

import argparse
import json
from pathlib import Path


BLUE = "#315F85"       # focal condition throughout the deck
GRAY = "#73808A"       # comparison conditions: readable at projector scale
INK = "#25292D"
MUTED = "#59636B"
AXIS = "#A6ADB3"
GRID = "#D4DADF"


def setup(font: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({
        "font.family": family,
        "font.size": 21,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 2.2,
        "savefig.facecolor": "white",
    })
    return plt


def axis(ax, ticks, xlabel, xlim):
    ax.set_xlim(0, xlim)
    ax.set_xticks(ticks)
    ax.tick_params(axis="both", length=0, pad=9, labelsize=21)
    ax.set_xlabel(xlabel, fontsize=22, labelpad=11)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(2.2)


def bars(ax, labels, values, colors, suffix, xlim, ticks, xlabel, value_fmt=None,
         label_size=23, value_size=24, height=.68):
    positions = list(range(len(labels) - 1, -1, -1))
    ax.barh(positions, values, height=height, color=colors, edgecolor="none")
    ax.set_yticks(positions, labels, fontsize=label_size)
    ax.set_ylim(-.55, len(labels) - .45)
    axis(ax, ticks, xlabel, xlim)
    for y, value in zip(positions, values):
        shown = value_fmt(value) if value_fmt else f"{value:.1f}{suffix}"
        ax.text(value + xlim * .015, y, shown, va="center", fontsize=value_size, color=INK)


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=.08, facecolor="white")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--headcount", type=Path, required=True)
    parser.add_argument("--token-drop", type=Path, required=True)
    parser.add_argument("--primary", type=Path, default=Path("results/mtf_heldout_primary_20261204.json"))
    parser.add_argument("--attention-control", type=Path,
                        default=Path("results/mtf_attention_control_20261205.json"))
    parser.add_argument("--order-swap", type=Path,
                        default=Path("results/mtf_order_swap_followup_20261205.json"))
    parser.add_argument("--curve-dir", type=Path,
                        help="Local directory containing frozen curve_q2l/v2q_20261202.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Refusing to overwrite existing figures: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    plt = setup(args.font)
    manifest = json.loads(args.manifest.read_text())
    hc = json.loads(args.headcount.read_text())["rows"]
    td = json.loads(args.token_drop.read_text())
    primary = json.loads(args.primary.read_text())["results"]
    attention = json.loads(args.attention_control.read_text())["cells"]
    swapped = json.loads(args.order_swap.read_text())["results"]
    assert manifest["heldout_answer_changes"]["AA"]["n"] == 134
    assert manifest["heldout_answer_changes"]["ST"]["n"] == 86
    assert manifest["head_only_changes"] == {"full": 62, "selected10": 62,
                                            "random10_mean": .7, "n": 156}
    assert manifest["position_second_choice"] == {"normal": 29, "full": 46,
                                                   "restore10": 30, "n_presentations": 48}
    assert [(row["k"], row["changed"]) for row in hc] == list(enumerate(
        [62, 62, 52, 54, 51, 36, 36, 25, 23, 13, 6]))

    # 6: original-paper effective layer ranges.  Values are not local measurements.
    fig, ax = plt.subplots(figsize=(12.8, 4.1))
    layers = [("フレーム間", 6, 15), ("動画→質問", 6, 20), ("質問→末尾", 16, 25)]
    for y, (_, first, last) in zip((2, 1, 0), layers):
        ax.barh(y, last - first + 1, left=first - .5, height=.51, color=BLUE)
        ax.text(last + 1.2, y, f"{first}–{last}", va="center", fontsize=22)
    ax.set_xlim(.5, 32.5)
    ax.set_ylim(-.55, 2.55)
    ax.set_yticks([2, 1, 0], [x[0] for x in layers], fontsize=21)
    ax.set_xticks([1, 6, 15, 20, 25, 32])
    ax.tick_params(axis="both", length=0, pad=9, labelsize=18)
    ax.set_xlabel("モデルの層（全32層）", fontsize=19, labelpad=11)
    ax.grid(axis="x", color=GRID, linewidth=1.1)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.23, right=.93, top=.93, bottom=.22)
    save(fig, args.out / "slide06.png"); plt.close(fig)

    # 7: Map the Flow Table 3, LLaVA-NeXT-7B-Video-FT, TVBench 5 tasks.
    fig, ax = plt.subplots(figsize=(12.8, 4.1))
    bars(ax, ["全接続", "有効経路（42%）", "無作為（42%）"], [51.5, 51.2, 40.1],
         [GRAY, BLUE, GRAY], "%", 64, [0, 20, 40, 60], "正解率（%）")
    fig.subplots_adjust(left=.25, right=.93, top=.93, bottom=.22)
    save(fig, args.out / "slide07.png"); plt.close(fig)

    # 8: local exploratory range knockout, Action Antonym dev 156.
    fig, ax = plt.subplots(figsize=(12.8, 4.1))
    bars(ax, ["フレーム間を遮断", "動画→質問を遮断", "質問→末尾を遮断"],
         [30 / 156 * 100, 60 / 156 * 100, 62 / 156 * 100], [GRAY] * 3,
         "%", 49, [0, 20, 40], "遮断なしと異なる回答（%）")
    fig.subplots_adjust(left=.30, right=.93, top=.93, bottom=.22)
    save(fig, args.out / "slide08.png"); plt.close(fig)

    # 13: blocking selected heads alone, distinct from restoring them in slide 14.
    d = manifest["head_only_changes"]
    fig, ax = plt.subplots(figsize=(12.8, 4.1))
    bars(ax, ["経路全体を遮断", "選抜10個だけ遮断", "無作為10個だけ遮断"],
         [d["full"], d["selected10"], d["random10_mean"]],
         [GRAY, BLUE, GRAY], "本", 75, [0, 20, 40, 60],
         "遮断なしと異なる回答（156本中）",
         value_fmt=lambda v: "0.7本（10組平均）" if v < 1 else f"{v:.0f}本")
    fig.subplots_adjust(left=.29, right=.93, top=.93, bottom=.22)
    save(fig, args.out / "slide13.png"); plt.close(fig)

    # 14: fixed file-level test; gray full/random versus blue selected restoration.
    fig, ax = plt.subplots(figsize=(15.1, 4.5))
    positions = [6, 5, 4, 2, 1, 0]
    labels = ["全遮断", "無作為10個を復元", "選抜10個を復元"] * 2
    values = []
    for task in ("AA", "ST"):
        d = manifest["heldout_answer_changes"][task]
        values.extend([100 * d["full"] / d["n"],
                       100 * d["random_restore10_mean"] / d["n"],
                       100 * d["restore_top10"] / d["n"]])
    ax.barh(positions, values, height=.66, color=[GRAY, GRAY, BLUE] * 2)
    ax.set_yticks(positions, labels, fontsize=23)
    ax.set_ylim(-.55, 7.15)
    axis(ax, [0, 20, 40], "遮断なしと異なる回答（%）", 47)
    ax.text(0, 6.70, "動作 134本", fontsize=24, fontweight="bold", color=INK)
    ax.text(0, 2.70, "場面 86本", fontsize=24, fontweight="bold", color=INK)
    for y, value in zip(positions, values):
        ax.text(value + .65, y, f"{value:.1f}%", va="center", fontsize=23, color=INK)
    fig.subplots_adjust(left=.24, right=.96, top=.97, bottom=.16)
    save(fig, args.out / "slide14.png"); plt.close(fig)

    # 16: a different cohort and endpoint (dev 156; number of changed answers).
    fig, ax = plt.subplots(figsize=(12.8, 4.1))
    x = [row["k"] for row in hc]
    y = [row["changed"] / row["n"] * 100 for row in hc]
    ax.plot(x, y, color=BLUE, linewidth=4.0, marker="o", markersize=9)
    ax.scatter([0, 10], [y[0], y[-1]], s=100, color=BLUE, zorder=3)
    axis(ax, [0, 2, 4, 6, 8, 10], "復元した選抜ヘッド数", 10)
    ax.set_xlim(-.3, 10.3); ax.set_ylim(0, 48)
    ax.set_yticks([0, 20, 40], ["0%", "20%", "40%"])
    ax.tick_params(axis="y", labelsize=21)
    ax.grid(axis="y", color=GRID, linewidth=1.5)
    ax.set_axisbelow(True)
    for xx, yy in ((5, y[5]), (10, y[-1])):
        ax.annotate(f"{yy:.0f}%", (xx, yy), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=21, color=INK)
    fig.subplots_adjust(left=.13, right=.95, top=.91, bottom=.22)
    save(fig, args.out / "slide16.png"); plt.close(fig)

    # 17: two distinct diagnostic samples and endpoints; keep separate panels.
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.25))
    a = axes[0]
    bars(a, ["全遮断", "選抜10個を復元"], [40 / 134 * 100, 25 / 134 * 100],
         [GRAY, BLUE], "%", 39, [0, 20], "異なる回答（%）",
         label_size=18, value_size=19)
    a.set_title("動画→質問｜動作134本", fontsize=20, color=INK, pad=17)
    b = axes[1]
    bars(b, ["遮断なし", "全遮断", "選抜10個を復元"], [29, 46, 30],
         [GRAY, GRAY, BLUE], "回", 57, [0, 20, 40], "2番目を選んだ回数（48回中）",
         value_fmt=lambda v: f"{v:.0f}/48", label_size=18, value_size=19)
    b.set_title("質問→末尾｜別標本12本×4通り", fontsize=20, color=INK, pad=17)
    fig.subplots_adjust(left=.14, right=.96, top=.83, bottom=.25, wspace=.63)
    save(fig, args.out / "slide17.png"); plt.close(fig)

    # 20: fixed 220-video timing, mean seconds, not a GPU-throughput claim.
    times = td["time"]["mean_seconds"]
    assert abs(times["standard"] - 1.3567816962405976) < 1e-9
    fig, ax = plt.subplots(figsize=(14.5, 4.1))
    bars(ax, ["遮断なし", "動画→質問を遮断", "動画トークンを削除"],
         [times["standard"], times["block_video_keys"], times["drop_video"]],
         [GRAY, GRAY, BLUE], "秒", 1.7, [0, .5, 1.0, 1.5],
         "2択採点1回の時間（秒）", value_fmt=lambda v: f"{v:.3f}秒")
    fig.subplots_adjust(left=.31, right=.91, top=.93, bottom=.22)
    save(fig, args.out / "slide20.png"); plt.close(fig)

    # 21: final summary uses the same bar grammar as the primary result.
    d = manifest["heldout_answer_changes"]["AA"]
    fig = plt.figure(figsize=(12.8, 4.6))
    ax = fig.add_axes([.19, .51, .76, .39])
    bars(ax, ["全遮断", "無作為10個を復元", "選抜10個を復元"],
         [100 * d["full"] / d["n"], 100 * d["random_restore10_mean"] / d["n"],
          100 * d["restore_top10"] / d["n"]], [GRAY, GRAY, BLUE], "%", 47,
         [0, 20, 40], "遮断なしと異なる回答（%）", label_size=22, value_size=23)
    ax.set_xlabel("")  # the subtitle carries the measure; keep the lower text clear
    fig.text(.03, .95, "質問→末尾｜動作134本・遮断なしと異なる回答", fontsize=23, color=INK)
    fig.text(.05, .29, "課題", fontsize=26, fontweight="bold", color=BLUE)
    fig.text(.16, .29, "内容判断と選択肢位置の影響を切り分ける", fontsize=25, color=INK)
    fig.text(.05, .15, "次へ", fontsize=26, fontweight="bold", color=BLUE)
    fig.text(.16, .15, "新しい演技で選択肢の順序を入れ替えて検証", fontsize=25, color=INK)
    fig.text(.05, .035, "別実験：動画トークン削除で2択採点の時間を短縮", fontsize=19, color="#3E4B54")
    save(fig, args.out / "slide21.png"); plt.close(fig)

    # 22 (appendix): original-paper Table E with the same restrained blue.
    from matplotlib.colors import LinearSegmentedColormap
    import numpy as np

    heat = np.array([[11.1, 6.3, .2, 0], [15.1, 21.5, 5.6, .2],
                     [1.2, 4.5, 19.3, 15.1]])
    fig, ax = plt.subplots(figsize=(12.8, 3.7))
    cmap = LinearSegmentedColormap.from_list("deck_blue", ["#EEF3F7", BLUE])
    ax.imshow(heat, cmap=cmap, vmin=0, vmax=22, aspect="auto")
    ax.set_xticks(range(4), ["6–10層", "11–15層", "16–20層", "21–25層"], fontsize=19)
    ax.set_yticks(range(3), ["フレーム間", "動画→質問", "質問→末尾"], fontsize=20)
    ax.tick_params(axis="both", length=0, pad=12)
    for y in range(3):
        for x in range(4):
            v = heat[y, x]
            ax.text(x, y, f"{(-v if v else 0):.1f}%", ha="center", va="center",
                    fontsize=21, color="white" if v >= 11 else INK)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=.23, right=.96, top=.98, bottom=.14)
    save(fig, args.out / "slide22.png"); plt.close(fig)

    # 23 (appendix): the four pre-specified fixed-test head restoration contrasts.
    fig, ax = plt.subplots(figsize=(12.8, 4.0))
    keys = ["q2l-AA", "v2q-AA", "q2l-ST", "v2q-ST"]
    labels = ["動作・質問→末尾", "動作・動画→質問", "場面・質問→末尾", "場面・動画→質問"]
    for y, key in zip([3, 2, 1, 0], keys):
        ep = primary[key]["endpoint"]
        mean = ep["mean_nat"]
        lo, hi = ep["bootstrap_percentile_95_nat"]
        ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="o",
                    color=BLUE, ecolor=BLUE, capsize=7, lw=4.0, ms=11)
        ax.text(2.45, y, f"{mean:.2f} [{lo:.2f}, {hi:.2f}]", va="center", fontsize=18)
    ax.axvline(0, color=AXIS, lw=1.2)
    ax.set_yticks([3, 2, 1, 0], labels, fontsize=20)
    ax.set_ylim(-.5, 3.5)
    axis(ax, [0, 1, 2], "無作為より通常に近づいた量（ロジット差）", 4.2)
    fig.subplots_adjust(left=.31, right=.97, top=.94, bottom=.23)
    save(fig, args.out / "slide23.png"); plt.close(fig)

    # 28-29 (appendix): distinct dev 78-video x 2-order restoration-rate curves.
    if args.curve_dir:
        for slide_no, path in ((28, "q2l"), (29, "v2q")):
            fn = args.curve_dir / f"curve_{path}_20261202.jsonl"
            rows = [json.loads(line) for line in fn.read_text().splitlines() if line.strip()]
            rows = [row for row in rows if row.get("stage") == "curve"]
            assert [row["k"] for row in rows] == [10, 20, 40, 80, 160]
            fig, ax = plt.subplots(figsize=(12.8, 3.9))
            xs = [row["k"] for row in rows]
            ax.plot(xs, [row["R"] * 100 for row in rows], "-o", color=BLUE,
                    lw=4.0, ms=9)
            for index in (0, 1):
                ax.plot(xs, [row["random"][index][0] * 100 for row in rows],
                        ":", color=GRAY, lw=3.0)
            ax.axhline(0, color=AXIS, lw=2.0)
            ax.set_xlim(4, 166); ax.set_ylim(-15, 105)
            ax.set_xticks(xs)
            ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
            ax.tick_params(axis="both", length=0, pad=9, labelsize=19)
            ax.grid(axis="y", color=GRID, lw=1.5)
            ax.set_axisbelow(True)
            fig.subplots_adjust(left=.09, right=.97, top=.94, bottom=.14)
            save(fig, args.out / f"slide{slide_no}.png"); plt.close(fig)

    # 31: both-option order-swap follow-up; descriptive answer changes.
    fig, ax = plt.subplots(figsize=(12.8, 4.5))
    ys = [6, 5, 4, 2, 1, 0]
    values = []
    for key in ("q2l-AA", "q2l-ST"):
        d = swapped[key]["by_baseline_position"]["swapped"]
        n = swapped[key]["n_videos"]
        values.extend([100 * (d["first"]["changed_full_block"] +
                              d["second"]["changed_full_block"]) / n,
                       100 * (d["first"]["changed_top10_restore"] +
                              d["second"]["changed_top10_restore"]) / n,
                       100 * (d["first"]["changed_random_mean"] +
                              d["second"]["changed_random_mean"]) / n])
    ax.barh(ys, values, color=[GRAY, BLUE, GRAY] * 2, height=.43)
    ax.set_yticks(ys, ["全遮断", "選抜10個を復元", "無作為10個を復元"] * 2,
                  fontsize=20)
    ax.set_ylim(-.55, 7.25)
    axis(ax, [0, 20, 40], "入れ替え後に遮断なしと異なる回答（%）", 50)
    ax.text(0, 6.73, "動作 134本", fontsize=20)
    ax.text(0, 2.73, "場面 86本", fontsize=20)
    for y, v in zip(ys, values):
        ax.text(v + .7, y, f"{v:.1f}%", va="center", fontsize=20)
    fig.subplots_adjust(left=.28, right=.94, top=.92, bottom=.18)
    save(fig, args.out / "slide31.png"); plt.close(fig)

    # 33: post-hoc attention-matched control; retain the original scope.
    fig, ax = plt.subplots(figsize=(12.8, 4.0))
    for y, key in zip([3, 2, 1, 0], keys):
        d = attention[key]
        mean = d["contrast_attn_minus_top10_nat"]
        lo, hi = d["bootstrap95"]
        ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="o",
                    color=BLUE, ecolor=BLUE, capsize=7, lw=4.0, ms=11)
        ax.text(1.65, y, f"+{mean:.2f}", va="center", fontsize=19)
    ax.axvline(0, color=AXIS, lw=1.2)
    ax.set_yticks([3, 2, 1, 0], labels, fontsize=20)
    ax.set_ylim(-.5, 3.5)
    axis(ax, [0, .5, 1, 1.5, 2], "対照のずれ − 選抜10個のずれ（ロジット差）", 2.2)
    fig.subplots_adjust(left=.31, right=.96, top=.94, bottom=.23)
    save(fig, args.out / "slide33.png"); plt.close(fig)

    # 34 uses slide 6's source figure and source attribution in native text.
    # 36: video-to-question descriptive answer changes, two fixed test tasks.
    fig, ax = plt.subplots(figsize=(12.8, 4.5))
    values = []
    for key in ("v2q-AA", "v2q-ST"):
        d = primary[key]["baseline_margin_sign_agreement_descriptive"]
        values.extend([100 * (d["full_path_block"]["n"] - d["full_path_block"]["agree"]) / d["full_path_block"]["n"],
                       100 * (d["top10_restore"]["n"] - d["top10_restore"]["agree"]) / d["top10_restore"]["n"],
                       100 * (d["random_restores_pooled"]["n"] - d["random_restores_pooled"]["agree"]) / d["random_restores_pooled"]["n"]])
    ax.barh(ys, values, color=[GRAY, BLUE, GRAY] * 2, height=.43)
    ax.set_yticks(ys, ["全遮断", "選抜10個を復元", "無作為10個を復元"] * 2,
                  fontsize=20)
    ax.set_ylim(-.55, 7.25)
    axis(ax, [0, 10, 20, 30], "遮断なしと異なる回答（%）", 38)
    ax.text(0, 6.73, "動作 134本", fontsize=20)
    ax.text(0, 2.73, "場面 86本", fontsize=20)
    for y, v in zip(ys, values):
        ax.text(v + .6, y, f"{v:.1f}%", va="center", fontsize=20)
    fig.subplots_adjust(left=.28, right=.94, top=.92, bottom=.18)
    save(fig, args.out / "slide36.png"); plt.close(fig)


if __name__ == "__main__":
    main()
