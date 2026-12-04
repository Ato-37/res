# 固定test全4条件の一括解析：効果を読む前の実装固定

2026-12-04。原規定は experiments/2026-12-03_wsl_heldout_expansion.md と実行ディレクトリprotocol.mdで一致。q2l-AAをprimary、q2l-ST/v2q-AA/v2q-STをsecondary、全4比較をHolm familyとする。効果計算はこの記録時点で未実行。

## 原規定
動画単位の endpoint = 同層無作為10組の平均 |介入後ロジット差−通常の差| − 選抜10の |介入後差−通常の差|。正なら選抜10が通常出力をよく再現。AA134/ST86を各経路で全数評価、除外なし、途中効果の閲覧なし。video bootstrap95、paired t、Holm4比較、符号付き差/正解側が上回る件数/通常との一致/全遮断の絶対差を報告。選抜とsplitを固定。0.3natは暫定であり、検証前の同等性主張を禁止。

## 未規定だった実装詳細：効果閲覧前に今回固定
原規定に後から書いてあったことにはしない。bootstrapはpercentile、20000回、seed0、NumPy linear quantile、95%の周辺区間（多重補正なし）。paired tは動画ごとの上記差を0と比較する両側検定、Holm4、alpha=.05。bootstrap区間と多重補正済み検定の役割を分ける。
通常との一致はmargin>0のbool一致として記述（0はnot-gold扱い）、厳密な0同点を別掲し、両者非0だけの一致と分母も併記。主endpointから同点を除外しない。全遮断は絶対差の平均とbootstrap区間を記述、pass/failは原規定にないため判定しない。TOST/同等性/0.3natによる判断を行わない。

## 完全性と独立監査
q2l-AAは既存35＋再開99を結合して134ユニーク、q2l-ST86、v2q-AA134、v2q-ST86。全cohortは固定splitに完全一致し、欠落・重複・非有限値なし。全行2択。分割SHA・選抜SHAをハード固定、10ヘッドの重複・無作為10組の層別数一致を検査する。
新解析コードは scripts/mtf_v2/analyze_frozen_heldout.py、SHA256 0285d3aad1ce33ce44d99808aec81be1e168029213ee4e81c2d73387c04d9da9。独立担当がsource/py_compile/synthetic/test loaderのみを再確認してGO。既存dev4条件の平均は従来解析器の丸め精度0.0001nat内で一致。test統計関数はこの記録前に呼んでいない。無分散でtが定義できなければnullで報告し、Holm family全体を補正不能とする。

## 実行予定（まだ未実行）
`~/external/mtf-venv/bin/python scripts/mtf_v2/analyze_frozen_heldout.py --part test --data-dir /tmp/mtf-heldout-20261203 --out-dir /tmp/mtf-heldout-primary-20261204-final`
保存済みJSONLをCPUで集計する。モデル/動画は開かず、新しいGPU推論はしない。新規出力先だけを使い、出力はID・質問文を含まない集計。実行後に結果と解釈を追記する。

## 結果（2026-12-04追記、Claude）

解析出力は同日17:26付で保存されていたが、記録前にCodexの作業が終了していた。Claudeが保存済みの`summary.json`（results/mtf_heldout_primary_20261204.json、SHA256 58ef0d41…）を確認し、元のJSONLから別コードで再計算した。件数、回答変更数、正答数、主指標の平均、Holm補正p値は一致。bootstrap区間は別seedで±0.004 nat以内。新しいGPU推論はしていない。完全性：4条件とも固定splitのtest全件（AA134／ST86）、ゼロ同点0。

| 条件 | 主指標 nat [bootstrap95] | Holm p | 回答変更 全遮断→上位10（無作為平均） | 正答 通常→全遮断→上位10 |
|---|---|---|---|---|
| q2l AA（primary） | 1.599 [1.410, 1.791] | 4.4e-33 | 49→7（48.9）/134 | 82→75→79 |
| q2l ST | 1.397 [1.199, 1.601] | 2.4e-22 | 27→10（27.0）/86 | 52→39→48 |
| v2q AA | 0.238 [0.037, 0.441] | 0.023 | 40→25（38.4）/134 | 82→76→79 |
| v2q ST | 0.686 [0.500, 0.868] | 5.5e-10 | 22→15（23.1）/86 | 52→38→51 |

解釈：固定した上位10の復元は、同層無作為10組より通常のロジット差に近い（4条件）。v2q AAの差は小さい。限界：1モデル・2択・固定した選択肢順（位置の偏りを含みうる）、正答率向上ではない、実用閾値は未検証で同等性判定なし、最小性・一意性・説明faithfulnessは示さない。

保存：生のJSONLは`/tmp`から`~/external/mtf_v2/outputs/heldout_20261203/`へ複製し一致確認（git管理外）。図の生成コードはscripts/mtf_v2/build_test_slide_figures.py。
