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
