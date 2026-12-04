# 動画トークン削除：失敗した数値一致の局所診断

## 目的と設定
本計測8本の3本目でfull-vocabulary logit最大差が0.0552444となり、事前許容0.05を超えて停止した。GPU: RTX 5070 Ti、PyTorch 2.11.0+cu128、Transformers 4.40.0、CUDA 12.8。同じ開発動画1本のみを、4条件×1反復・層別hidden-state採取付きで診断。モデル、8フレーム、bf16/fp32 readout、元のposition IDs、KV cacheなしを維持。診断は既存キューと同時実行せず、systemd user別サービスで実施。終了済み。

## 観測
- 1/1本を観測。no-op差0、遮断/削除の最大logit差0.0552444458、選択肢差の誤差0.0034446716。回答は同一。
- 数値一致スクリーニングは再び不合格。診断モードの終了コード0は合格を意味しない。
- 保持トークンの層出力差は21層から存在。最大差21層0.0625、22層0.25、32層8.0。RMSは21層0.000989、32層0.021898。
- tiny LlamaのCPU合成確認ではfp32/bf16で正しいmask/position処理の一致を確認し、誤マスク・位置振り直しの負対照を検出。ただし対象モデルのGPU数値差を説明する証拠ではない。

## 解釈と制限
shape変化に伴うbf16丸め差は候補だが未確定。許容値を緩めず、本計測の残6本を再開していない。診断フック付きの秒数を高速化の測定結果として扱わない。本計測の有効成功件数は2/8のまま。追加試験は原因候補を区別する測定計画を固定してから行う。

## 再現コードと次
`scripts/mtf_v2/diagnose_token_drop.py` の `--diagnose --skip 110 --n 1 --reps 1 --out <new-jsonl>` は実行済み診断に対応する。GPU使用とモデル/ローカルデータが必要。合成確認は `~/external/mtf-venv/bin/python scripts/mtf_v2/test_token_drop_synthetic.py`（CPUのみ）。元動画識別子・生データは公開しない。最小派生記録は results/mtf_token_drop_diagnosis_20261204.json。
