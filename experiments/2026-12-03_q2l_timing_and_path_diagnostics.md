# 2026-12-03 q2l 推論時間と後続の経路診断

## 設定

- ローカルの開発用データに限定。公式 LLaVA-NeXT-7B-Video-FT、RTX 5070 Ti 16GB、8フレーム、pooling 8×12×12。eager attention、bf16 モデル、fp32 lm_head、KV cache 無効。TVBench test は開いていない。選択肢は元の表示順。
- 公式コードのローカル高速コピーは 566f3ed064d324408fdf96f7a921ebf1e65f0908 を基点とする変更済みツリー。実行時ファイル SHA-256 は `causal_intervention_tools.py` f4a71943fea534a447bd931d698a21e60aa2581cd2dff6d1f5095a97fad96435、`model_utils.py` 94eaace0fcb7e4872b93a99ab5e60973f48befa6784c3dc55cfaec7f48f3d37a、`config_dataset.py` 8187c09d56115c7639eef55139bf6e817390a23dd884f1bb4f3274dc8793629a。チェックポイント設定の SHA-256 は 060f328ea5974b903985237d2dd59219642b388da30ea42bd44691561dc846a9、重み索引は 73af906b5ac12aea6eddf104d482d2a50bca30b20d61ee9f6c5269d3427a6991。重み本体の SHA-256 は未計測。
- ファイルキャッシュをロード前と2動画ごとに既存の fadvise スクリプトで解放。CUDA allocator は各 forward 前に空ける。MemAvailable 2 GiB 未満なら停止。生動画・注釈・ファイル名は公開しない。利用権は再検証していない。
- 実行許可はユーザー指示。運用ログの扱いは ASSUMED-CLEARED (pending user confirmation)。

## 速度

Action Antonymの開発用108本目でスモーク。開発用109–116本目を各3反復。通常、因果マスクを同値のマスクで差し替える no-op、質問→末尾の上位10復元、既報 M1 の5ヘッド復元の4条件。各 forward の前後で CUDA 同期し、動的マスク構築と forward を計時。入力処理・ファイルキャッシュ解放・各 forward 前の CUDA allocator 解放を計時区間から除いた。条件は位置を動画内で回転し、初回は各条件をウォームアップ。動画内3反復の中央値で比較し、動画単位の差を10,000回ブートストラップ。報告は記述的で多重検定は行わない。

測定対象は選択肢を採点する1回の eager forward。上位10は6層、M1は3層でヘッド別の密なマスクを作り、他の対象層は単一マスクをブロードキャストする。GPUの注意演算自体は密で、脱マスク化による省演算や逐次生成速度の測定ではない。小標本の正答率は参考値。


### 速度結果

スモーク 1/1、速度本計測 8/8、各条件24 forward、エラー0。動画別中央値の全体中央値は標準1.270 s、no-op 1.267 s、上位10 1.414 s、M1 1.293 s。標準に対する動画内対応平均との差（95%ブートストラップ区間）は no-op −0.0014 [−0.0102,+0.0060] s、上位10 +0.1495 [+0.1330,+0.1658] s、M1 +0.0247 [+0.0151,+0.0342] s。M1−上位10は −0.1248 [−0.1373,−0.1121] s。正解数は5、5、4、5/8。標準からの回答変更は0、0、1、2/8。速度本計測の全24 no-op 出力で標準との差は0 nat。既存の元順評価とも標準、上位10、M1の全72反復を照合し、最大差は6e-8 nat。

ピークのPyTorch allocated 約17,602 MiB・reserved 18,080 MiBは物理VRAM 16,303 MiBを超えており、WSLの共有メモリ利用があり得る。VRAM使用量そのものとして解釈できない。主な差は現行の動的マスク構築を含む実装の差。標準推論からの高速化は観測されなかった。

再現コマンド（ローカルのデータ・環境が必要）:

```bash
run_dir=$(mktemp -d /tmp/mtf-timing.XXXXXX)
~/external/mtf-venv/bin/python scripts/mtf_v2/flow_q2l_timing.py --n 1 --reps 1 --out "$run_dir/smoke.jsonl" &&
~/external/mtf-venv/bin/python scripts/mtf_v2/flow_q2l_timing.py --n 8 --reps 3 --out "$run_dir/timing.jsonl" &&
python3 scripts/mtf_v2/summarize_local_diagnostics.py "$run_dir/timing.jsonl" "$run_dir/summary.json"
```

## 動画→末尾

実行前に固定した探索的 2×2 比較。Action Antonymの開発用108本目でマスクの差分と有限出力を確認し、117–140本目を1回ずつ評価する。D は動画→末尾の直接接続のみを全32層で遮断。Q は動画→質問を層6–20で遮断。DQ は両者の和集合。陽性対照は全層の動画キー→動画後の全行を遮断。各動画で標準条件の回答方向にマージンの符号をそろえた c を使う。単一主要量は `(c_Q − c_DQ) − (c_standard − c_D)`。正の値は、動画→質問を遮断した状態で直接経路の遮断がより強く作用したことを示す。動画単位のブートストラップ95%区間。陽性対照の平均低下の区間が0を含む場合、主解析の差が検出されなくても実質的なゼロとは解釈しない。マスクで生じた相互作用までの結果で、実際の情報伝達の一意な経路を特定するものではない。

### 遮断結果

スモーク 1/1、本計測 24/24、計120 forward、失敗0。動画→質問の単独遮断・陽性対照・標準の全72マージンは既存同一動画の結果と最大6e-8 nat差。D、Q、DQ、陽性対照の回答変更は0、9、8、8/24。D の絶対マージン差の平均は0.059 nat、Q は1.266、DQ は1.272。探索的な符号付き確信度差は D +0.038 [+0.010,+0.069] nat。

主要交互作用は −0.0176 [−0.0683,+0.0369] nat、陽性対照の確信度差は −0.3883 [−1.0119,+0.2351] nat。区間は動画 bootstrap 95%。陽性対照は事前の方向付き基準を満たさなかった。直接遮断で回答が変わらなかったのはこの24本での記述で、迂回経路の不存在・同等性は主張しない。平均絶対変化では陽性対照も1.316 nat動くが、事後に主指標を置き換えない。

```bash
run_dir=$(mktemp -d /tmp/mtf-direct.XXXXXX)
~/external/mtf-venv/bin/python scripts/mtf_v2/flow_direct_path.py --n 1 --reps 1 --out "$run_dir/smoke.jsonl" &&
~/external/mtf-venv/bin/python scripts/mtf_v2/flow_direct_path.py --n 24 --reps 1 --out "$run_dir/direct.jsonl" &&
python3 scripts/mtf_v2/summarize_local_diagnostics.py "$run_dir/direct.jsonl" "$run_dir/summary.json"
```

## 動画→質問のペア復元

実行前に固定した開発用探索。既存順位の上位4ヘッド（0始まり: 12.25, 11.14, 11.26, 11.17）だけを使い、全6ペアを評価する。スモークはAA dev 108本目、評価は141–156本目の16本。既存の選抜30本とは別だが、過去の別評価には使用済み。選択肢の中身を元順・入替の2条件で測る。各順で遮断なし、動画→質問の全遮断、4単独復元、6ペア復元を各1回、計384 forward。単一の主量は同時復元から二つの単独復元を引き全遮断を加えた差の、6ペア・2順の動画内平均。符号は各順の標準マージンに揃え、標準タイは0。95%の動画ブートストラップ区間を報告し、全遮断の確信度低下を陽性対照とする。個別ペアと単独復元は記述のみ。選んだ4ヘッドの平均的な非加算性の診断で、順位の外にある組や高次相互作用は評価外。

```bash
run_dir=$(mktemp -d /tmp/mtf-pairs.XXXXXX)
~/external/mtf-venv/bin/python scripts/mtf_v2/flow_v2q_pair_pilot.py --n 1 --reps 1 --out "$run_dir/smoke.jsonl" &&
~/external/mtf-venv/bin/python scripts/mtf_v2/flow_v2q_pair_pilot.py --n 16 --reps 1 --out "$run_dir/pairs.jsonl" &&
python3 scripts/mtf_v2/summarize_local_diagnostics.py "$run_dir/pairs.jsonl" "$run_dir/summary.json"
```

### ペア復元の結果

スモーク1/1（両順のペア再実行が許容差1e-4 nat内）、本計測16/16 ×2順×12条件＝384 forward、失敗0。全指定層のマスク適用を各forwardで確認。既存の元順・入替評価と標準および全遮断の64マージンを照合し、最大差6e-8 nat。標準タイ0。

全遮断の確信度差は −1.204 [−2.034,−0.418] natで陽性対照通過。主要な平均ペア交互作用は −0.087 [−0.133,−0.037] nat（動画ブートストラップ95%）。単独復元を足した予測より、同時復元が平均で小さかった。各ペアの平均値は −0.215〜−0.025 nat（個別検定なし）。同じ層のヘッドを含むこの4候補での局所診断。上位160の回復曲線を説明し切るものではなく、上位4以外の組・高次相互作用・別タスクは未検証。追加のペア探索は行わず、卒論の確認には q2l 上位10と同層ランダム対照を固定したラボサーバーの test 一回評価を優先する。

最後のキャッシュ解放後、WSL は空き18 GiB、利用可能20 GiB、ファイルキャッシュ等2.6 GiB（丸め値）。
