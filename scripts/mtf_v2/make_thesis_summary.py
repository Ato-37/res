"""Render the final thesis-slide summary using the deck's restrained palette."""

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
    fig, ax = plt.subplots(figsize=(12, 4.1))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.1)
    ax.axis("off")
    blue, dark, gray = "#2F5D8A", "#25292D", "#DCE1E4"
    rows = [
        (3.42, "結果", "質問→末尾の10ヘッド復元で、回答変更率 36.6% → 5.2%", "動作134本。遮断なしの回答との比較"),
        (2.35, "課題", "映像の内容判断と、選択肢の位置への影響を切り分ける", "動画→質問の復元は限定的"),
        (1.28, "次へ", "新しい演技の映像で、選択肢の順序を入れ替えて検証", ""),
    ]
    for y, label, main, sub in rows:
        ax.text(.25, y, label, color=blue, fontsize=22, va="center", weight="bold")
        ax.text(1.8, y+.12 if sub else y, main, color=dark, fontsize=20, va="center")
        if sub:
            ax.text(1.8, y-.33, sub, color="#555C61", fontsize=15, va="center")
        if y > 1.3:
            ax.plot([.25, 11.75], [y-.57, y-.57], color=gray, lw=1.4)
    ax.text(.25, .28, "別実験：動画トークンの削除により、2択採点の時間も短縮", color="#555C61", fontsize=15)
    fig.savefig(a.out, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
