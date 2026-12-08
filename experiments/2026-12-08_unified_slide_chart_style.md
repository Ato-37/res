# 中間発表スライドのグラフ意匠統一（2026-12-08）

## 目的・対象

ユーザー指摘の、グラフ間で色・文字・軸・余白が揃っていない問題を修正した。対象は Google Slides `1NO7BP04r2Mnm8BAo8PkUkTXfjk7CK9IWzJ9XR7usoMk` の39枚版。新たな推論や統計解析は行っていない。

## 実施

- `scripts/mtf_v2/render_unified_deck_graphs.py` に共通設定を集約。白地、青 `#315F85`（主な条件・選抜）、灰 `#A8ADB3`（比較）、文字 `#25292D`、Yu Gothic、軸・目盛り・ラベルの大きさを統一した。図内の装飾色は増やしていない。
- 本編6・7・8・13・14・16・17・20・21、補足22・23・28・29・31・33・34・36の図を同じ生成器から作り直した。34は6と同じ元論文の層範囲図を再利用。図の位置・大きさも調整し、13/14/20/21の文字との接触を解消した。33の本文は短縮した。
- 入力は `results/figures/mtf_thesis_dec07/manifest.json`、`results/mtf_head_count_20261205.json`、`results/mtf_token_drop_accuracy_20261205.json`、`results/mtf_heldout_primary_20261204.json`、`results/mtf_attention_control_20261205.json`、`results/mtf_order_swap_followup_20261205.json`、およびローカル保存の凍結済み開発用曲線 JSONL。元論文値はスライド6・7の既存値を保持した。
- 再生成コマンド：`MPLCONFIGDIR=/tmp/mtf-mpl PYTHONPYCACHEPREFIX=/tmp/mtf-pycache /home/ato121/external/mtf-venv/bin/python scripts/mtf_v2/render_unified_deck_graphs.py --font /mnt/c/Windows/Fonts/YuGothM.ttc --manifest results/figures/mtf_thesis_dec07/manifest.json --headcount results/mtf_head_count_20261205.json --token-drop results/mtf_token_drop_accuracy_20261205.json --curve-dir /home/ato121/external/mtf_v2/outputs --out /tmp/mtf-unified-dec08-all3`。出力先が空でなければ上書きを拒否する。

## 確認

- 39/39枚を Google Slides のサムネイルで再描画し、本編・補足の一覧と変更ページの原寸を目視確認した。独立監査が6枚目の棒とラベルの接触を発見し、最後に6枚目を修正版で差し替えて原寸で再確認した。現在の6枚目に接触はない。
- `py_compile` と `git diff --check` は通過。生成器は凍結した主要値をアサートする。
- 独立監査で補足23・28・29・31・33・36の値を凍結 JSON/JSONL と照合し、一致を確認。開発用156本の13枚目は30・60・62件を既存 JSONL からCPUで独立集計し一致。図の数値の変更なし。

## 限界・次

画面上の画像監査であり、実機投影や発表者の通し発声は未実施。図の再生成は新しい有効性の証拠を加えない。残る作業は実機投影での可読性確認と15分通し練習。新規 GPU ジョブには触れていない。
