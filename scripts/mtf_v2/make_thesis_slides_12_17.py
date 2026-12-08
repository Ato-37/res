"""Rebuild slides 12 and 17 from frozen counts with one consistent style."""

import argparse
import json
from pathlib import Path


def selection(out: Path, font: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    w, h = 2400, 680
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    blue, ink, muted, rule = "#315F85", "#232323", "#40505A", "#AEB8C0"
    bold_font = Path("/mnt/c/Windows/Fonts/YuGothB.ttc")
    title = ImageFont.truetype(str(bold_font), 64)
    body = ImageFont.truetype(str(font), 54)
    note = ImageFont.truetype(str(font), 50)
    for x in (810, 1600):
        d.line((x, 75, x, 605), fill=rule, width=7)
    columns = [
        (70, "① 経路を遮断", ["対象経路の", "注意接続を遮断"], "全候補の比較基準"),
        (865, "② 1個ずつ試す", ["候補ヘッドを", "個別に復元"], "30動画で点数差を平均"),
        (1660, "③ 上位10を選ぶ", ["元の回答側の", "点数差が戻る順"], "順位を固定して別動画へ"),
    ]
    for x, heading, lines, caption in columns:
        d.text((x, 97), heading, font=title, fill=blue)
        for i, line in enumerate(lines):
            d.text((x+20, 283+i*80), line, font=body, fill=ink)
        d.text((x+20, 547), caption, font=note, fill=muted)
    im.save(out)


def limits(out: Path, font: Path, attention: Path, manifest: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    a = json.loads(attention.read_text())["cells"]["v2q-AA"]
    p = json.loads(manifest.read_text())["position_second_choice"]
    assert a["n"] == 134 and a["answers_changed"]["full"] == 40
    assert a["answers_changed"]["restore_top10"] == 25
    assert p == {"normal": 29, "full": 46, "restore10": 30, "n_presentations": 48}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.0))
    blue, gray, ink = "#315F85", "#A8ADB3", "#232323"
    for ax in axes:
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(axis="both", length=0)
    ax = axes[0]
    vals = [40/134*100, 25/134*100]
    ax.barh([1, 0], vals, height=.46, color=[gray, blue])
    ax.set_yticks([1, 0], ["全遮断", "10個を復元"], fontsize=20)
    ax.set_xlim(0, 39); ax.set_ylim(-.52, 1.55)
    ax.set_xticks([])
    ax.set_title("動画→質問｜通常と異なる回答", fontsize=21, color=ink, pad=21)
    ax.text(0, 1.37, "動作134本", fontsize=17, color="#58636B")
    for y, value in zip([1, 0], vals):
        ax.text(value+.8, y, f"{value:.1f}%", va="center", fontsize=18, color=ink)

    ax = axes[1]
    vals = [29, 46, 30]
    ax.barh([2, 1, 0], vals, height=.43, color=[gray, gray, blue])
    ax.set_yticks([2, 1, 0], ["遮断なし", "全遮断", "10個を復元"], fontsize=20)
    ax.set_xlim(0, 55); ax.set_ylim(-.55, 2.62)
    ax.set_xticks([])
    ax.set_title("質問→末尾｜2番目を選択", fontsize=21, color=ink, pad=21)
    ax.text(0, 2.45, "別標本：開発12本×4通り", fontsize=17, color="#58636B")
    for y, value in zip([2, 1, 0], vals):
        ax.text(value+1, y, f"{value}/48回", va="center", fontsize=18, color=ink)
    fig.subplots_adjust(left=.12, right=.97, top=.76, bottom=.08, wspace=.58)
    fig.savefig(out, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", type=Path, required=True)
    ap.add_argument("--attention", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--selection-out", type=Path, required=True)
    ap.add_argument("--limits-out", type=Path, required=True)
    args = ap.parse_args()
    selection(args.selection_out, args.font)
    limits(args.limits_out, args.font, args.attention, args.manifest)


if __name__ == "__main__":
    main()
