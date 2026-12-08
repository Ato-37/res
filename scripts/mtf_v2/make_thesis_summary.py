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
    ax.text(.3, 3.75, "質問→末尾｜動作134本", color=dark, fontsize=19)
    columns = [(.3, "全遮断", "36.6%", "#737A80"),
               (4.25, "無作為10個を復元（10組平均）", "36.5%", "#737A80"),
               (8.3, "選抜10個を復元", "5.2%", blue)]
    for x, label, number, color in columns:
        ax.text(x, 3.1, label, fontsize=15 if x == 4.25 else 17, color=dark)
        ax.text(x, 2.35, number, fontsize=34, color=color)
    ax.text(.3, 1.98, "遮断なしの回答と異なる割合", fontsize=15, color="#555C61")
    ax.plot([.3, 11.7], [1.75, 1.75], color=gray, lw=1.4)
    ax.text(.3, 1.3, "課題", color=blue, fontsize=20, va="center")
    ax.text(1.65, 1.3, "内容判断と選択肢位置の影響を切り分ける", color=dark, fontsize=20, va="center")
    ax.text(.3, .68, "次へ", color=blue, fontsize=20, va="center")
    ax.text(1.65, .68, "新しい演技の映像で、選択肢の順序を入れ替えて検証", color=dark, fontsize=20, va="center")
    ax.text(.3, .11, "別実験：動画トークンの削除で2択採点の時間を短縮", color="#555C61", fontsize=14)
    fig.savefig(a.out, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
