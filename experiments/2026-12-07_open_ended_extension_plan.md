# 自由記述(open-ended)への拡張: 準備と事前登録案(2026-12-07, Claude)

状態: **準備のみ。本実験(dev全体・test)は未実行。** 実験出力は `~/external/mtf_v2/outputs/open_ended_20261207/`(git管理外)。

## 1. 元論文との対応(出典: arXiv 2510.13251v2 HTML 版。App. B は要約経由で、逐語確認は未了)
- App. B.1 単一トークン生成: Action Antonym / Moving Direction / Object Count。選択肢を除き、文の続きを書かせる形式。指標は §2.2 と同じ「相対確率変化 ((p_knockout−p_base)/p_base)×100」。モデル自身の最大確率トークンを追う(正解ラベル不要)。
- App. B.2 複数トークン生成: spaCy で動詞を検出し、n番目の動詞(アンカー)を生成する時点の確率変化を5経路(video→question, question→last, video→last, video→非末尾応答, 非末尾応答→last)で追う。VCGBench。
- 公式コード(analysis/information_flow_analysis_open_ended.py)は B.2 に相当し、動詞3個以上の応答のみ、9層窓を層方向にずらす。
- 未確認: B の逐語、サンプル数、デコード設定(HTML の末尾 15.5k 字は未読)。

## 2. 本研究の拡張(B.1 型に揃えた単一トークン版)
- プロンプト: 公式 `tvbench_open_ended` データセット + `eval_mvbench_open_ended` 会話 + データセットの答え書き出し("The action being performed in the video [regarding the OBJ] is to")。B.1 の「文の続き」形式に対応するが、B.1 の正確なテンプレートとの一致は未確認。
- **主指標(正解判定なし)**: 通常時の最大確率トークンの対数確率の変化 dev = log p_cond(a) − log p_normal(a)(a は通常時の貪欲な先頭トークン)。相対%変化 (exp(dev)−1)×100 も併記(論文と比較可能)。
- 副指標(記述のみ): 正解/誤答の先頭トークンの対数オッズ。AA の全 186(dev)/134(test)動画で先頭トークンは正解≠誤答(トークナイザ監査済み)。モデルが両方と異なる語(例 "tie")を答える動画があり、正解判定は不安定。主指標には使わない。
- 条件(各動画 1+14 回の1回順伝播、fp32 lm_head、use_cache=False): normal, full(経路全ヘッド遮断), restore_top10, restore_lm0..9(層一致の無作為、既存実験と同シード・同セット(照合済み)), restore_attn(高注意量対照), block_top10。
- ヘッド: 既存の凍結 top10(results/mtf_attention_control_sets_20261205.json, SHA-256 固定)。**多肢選択で選んだヘッドの転用**であり、自由記述で選び直してはいない。
- 経路: q2l(層15–24)、v2q(層5–19)。scope=question は論文と同じ「質問文のみ」(選択肢なしなので多肢選択時より短い)、scope=text は質問+答え書き出しで、本研究独自の拡張。

## 3. 分かっている制約(スモーク/パイロット所見。dev・先頭数本のみ、結論ではない)
- scope=question では全遮断でも主指標がほぼ動かない(v2q: 全遮断 −0.02/−0.09 nat、2本)。q2l(question)も同様の傾向(正解/誤答差の指標で −4.15→−4.26)。元論文 B.1 も「選択肢なしでは last 位置が統合の拠点」と述べており、video→last 経路の方が重要な可能性が高い。→ **肯定的対照が成立しない場合、この経路の帰無はuninformativeと報告する(AGENTS §5)。**
- scope=text の q2l は1本目で全遮断が動いた(−4.15→−5.28、正解/誤答差)が、パイロットは中断し、未集計。

## 4. 実装(コミット対象)
- scripts/mtf_v2/flow_open_ended.py(実行)、open_ended_io.py(純関数)、analyze_open_ended.py(解析)、test_open_ended.py(CPU 6件通過)。
- GPU スモーク: q2l n=2(生成8トークン付き)と v2q n=2 は完走。生成は prefill のみ遮断(公式ラッパーと同じ)。
- 多肢選択プロンプトで既存結果と一致するかの照合は **未実施**(次の作業1)。

## 5. 次の作業(順序)
1. 既存多肢選択 dev 数本で、本スクリプトの遮断・指標が既存出力と一致するパリティ確認。
2. 経路特性評価(dev 30本・全遮断のみ): q2l/v2q(question)/(text)/video→last(未実装)のうち、主指標を動かす経路を特定(肯定的対照の事前確認)。
3. video→last を動かす経路が必要なら、選抜30本で自由記述用ヘッド選抜を新規に行い、凍結してから dev→test。
4. 事前登録(N、閾値 delta_min は dev データから導出: 決定境界近傍の割合、0.2×SD、ノイズ床。主解析1つ、Holm、TOST)は dev 実行前に追記する。**このファイルでは未固定。**
5. 論文 B.2 型(複数アンカー、非末尾応答経路)は別枝。必要なら VCGBench 等の自由生成で。

## 6. 主張の範囲
測るのは「通常の自由記述の先頭トークンの確率が、ヘッド単位の遮断/復元でどう変わるか」であり、正解率でも説明の忠実性でもない。結果は LLaVA-NeXT-7B-Video-FT、Action Antonym、8フレームの範囲。
