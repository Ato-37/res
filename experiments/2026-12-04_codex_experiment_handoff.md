# 2026-12-04 Codex への引き継ぎ: 実験の続き

2026-12-04 21:13 JST、利用者指示で全実験を停止（Claude）。GPU 490 MiB / 3%、研究プロセスなし。順序追試の効果は誰も見ていない。

## 停止時点

| 順 | 実験 | 状態 |
|---|---|---|
| 1 | 固定test q2l 順序入れ替え追試（variant so） | 動作 134/134 完了。場面 78/86（残り8本）。解析は未実行（summary.json なし） |
| 2 | 動画トークン削除 8本×3反復 | 未開始（1のキューの後半） |
| 3 | ヘッド数掃引（q2l、動作dev156、復元4・6〜10個、約1時間） | 未開始（出力なし） |

出力: `~/external/mtf_v2/outputs/order_swap_20261204/`、`~/external/mtf_v2/outputs/head_count_20261204/`。既存の2つの swap JSONL は末尾まで完全で、動画の重複なし。

## 再開
GPUが空き、`flow_*` / `queue_*` がないことを確認してから、この順で起動する（3は1・2のユニット `mtf-orderswap-dec04` が終わるまで待つ作りなので、ユニット名を変えない）。

```bash
systemd-run --user --unit=mtf-orderswap-dec04 /bin/bash $HOME/res_mtf_local/scripts/mtf_v2/queues/queue_order_swap_20261204.sh
systemd-run --user --unit=mtf-headcount-dec04 /bin/bash $HOME/res_mtf_local/scripts/mtf_v2/queues/queue_head_count_20261204.sh
```
- ユニット名が残っていて起動できない場合は `systemctl --user reset-failed` を実行する。
- 1は完了済みの動画を飛ばす（`--done_from`）。動作はモデルを読み込んで metadata だけの新ファイルを作る想定。解析は同じ接頭辞の全ファイルを読む。コード上の確認のみで、再開は未実行。
- 3のキューは、途中停止から再開した場合（既存 sweep ファイルがある場合）、解析を実行しない。その場合は `analyze_head_count.py` が `--new` を1ファイルしか受けないため、行の結合方法を確認して手で解析する。
- 30分ごとの進捗記録タイマー `mtf-progress-dec04.timer` も停止した。再設定は必須でない。
- `mtf-followup-dec04.service` の failed 表示は以前のトークン削除の失敗。今回の停止とは無関係。

## 完了後にやること
1. 順序追試: `order_swap_20261204/summary.json`。計画 `experiments/2026-12-04_order_swap_test_plan.md`。この指標では「内容の判断の回復」と「位置の偏りの打ち消し」を区別できない。元の固定testと同じ動画の再利用で、独立な確認ではない。
2. トークン削除: `token_drop_summary_*.json`。キューに書かれた基準は「回答一致かつマージン誤差 0.02 nat 以下」。以前の 0.05 の数値一致ゲート不合格の経緯があるので、`experiments/2026-12-04_token_drop_diagnosis.md` を読み、基準の違いを明記して報告する。結果を見て基準を緩めない。
3. ヘッド数掃引: `head_count_20261204/summary.json` の parity（全遮断・上位5・上位10が旧結果と一致）を先に確認。計画 `experiments/2026-12-04_head_count_sweep_plan.md`。事後の探索であり、10個は変更しない。
4. 結果をスライド（順序追試: 12・14・15・16枚目、掃引: 11枚目）と発表者ノートに反映し、全ページを描画して確認。
5. 日付ログと `docs/AGENT_HANDOFF.md` を更新し、集計のみ公開して commit/push。

## 併せて読む
- `experiments/2026-12-04_codex_handoff_review.md`: スライドの修正点（最重要はモデル名等の欠落と、動作testの別視点重複）。
- `docs/AGENT_HANDOFF.md`、`AGENTS.md`。
- 追加のヘッド・層の探索は再開しない。GPUは1ジョブのみ。禁止: force-push、hard reset、生動画・注釈・重み・認証情報・個人情報のコミット、未実行の結果を実行済みと報告すること。
