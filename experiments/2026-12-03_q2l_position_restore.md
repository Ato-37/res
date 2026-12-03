# 2026-12-03 q2l 上位10復元と選択肢の位置

## 目的・方法

質問→末尾の経路を全遮断すると2番目の選択肢へ偏る。全遮断から事前選抜済みの上位10の接続を復元して、この偏りが弱まるかを測る。TVBench Action Antonym dev の109番をスモーク、157–168番の12本を本計測に指定した。ヘッド選抜の先頭30本とは異なるが、他の開発用実験に使用済み。未使用testは開いていない。

フレーム8、pooling 8×12×12、公式LLaVA-NeXT-7B-Video-FT、RTX 5070 Ti、eager・bf16本体・fp32 lm_head・KVキャッシュなし。元の並び、内容のみ交換、記号のみ交換、両方交換の4パターン。層16–25の質問→末尾について、通常、全遮断、上位10だけ遮断、全遮断から上位10だけ復元を比較。A/Bのlog probabilityを保存。各動画で4パターンを平均し、2番目を選ぶ率の「全遮断−上位10復元」を主指標とした。95%区間は動画単位の10,000回percentile bootstrap（seed 0）。その他は記述的。ファイルキャッシュ解放はモデル開始前と2動画ごと、各forward前にCUDA allocatorのキャッシュを解放。ASSUMED-CLEARED (pending user confirmation)。配布は集計とコードのみ。データ権利は未再検証。

スライドの具体例は既存のヘッドと順序入替の結果を突合した別の開発用動画。元順で標準が正答、全遮断が誤答、上位10復元が正答の条件を満たし、記号交換で全遮断時の2番目選択も確認できる最初の例を使った。二択内スコアは log probability の A/B のみで再正規化。実例であることと、選んだ1例であることをスライドに明記。動画や元データの文章は配布せず、動作を日本語で短く言い換えた。

実行時ランナーSHA-256は e34037b9621e2a811c23bf2987c8ab1d2699ea1d7adc66e890e210bedbeed17a。公開版は空の注意集計を明示する挙動等価の整理を適用した。

## 結果

スモーク1/1。本計測12/12、4並び×4条件で192記録、失敗0。既存実装の入力準備時にも各並びで未記録の標準forwardを1回行うため、本計測の実行は計240 forward。標準、全遮断、上位10のみ遮断、上位10のみ復元の2番目選択は29、46、46、30/48。全遮断から上位10復元への減少は33.3ポイント（95%動画bootstrap 20.8–45.8）。遮断なしからの回答変更は0、17、17、1/48。正答数は25、26、26、26/48。正解マージンの標準からの絶対ずれは全遮断に比べ復元時に平均2.035 nat小さい（記述的な95%区間 1.743–2.334）。独立監査で、標準・全遮断・上位10のみ遮断の288対数確率が旧スワップ実験と完全一致し、元順での復元マージン12値が旧ヘッド実験と最大2.30e-7 nat差。

上位10の復元によって元の回答に近づき、遮断で出た2番目への偏りが弱まった。正答数は全遮断から増えなかった。この規模・開発用データで、未使用動画への一般化や正答率向上は未確認。

## 再現コマンド

```bash
run_dir=$(mktemp -d /tmp/mtf-q2l-position.XXXXXX)
out_dir="$HOME/external/mtf_v2/outputs"
for start_count in 108:1 156:12; do
  start=${start_count%:*}
  count=${start_count#*:}
  ~/external/mtf-venv/bin/python scripts/mtf_v2/flow_q2l_position_cases.py \
    --skip_n "$start" --n_per_task "$count" --task 'Action Antonym' \
    --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout \
    --select_q2l "$out_dir/loo_select_AA_q2l_20261129.json" \
    --select_v2q "$out_dir/loo_select_AA_v2q_20261129.json" \
    --out "$run_dir/$start.jsonl" || break
done
python3 scripts/mtf_v2/summarize_q2l_position_cases.py "$run_dir/156.jsonl" "$run_dir/summary.json"
```
