# N=8補強キューの開封前コード監査と修復

2026-12-05 Codex、04:39 JST。再開時HEAD97ef733。共有文書と新計画を再読し、mtf-n8-dec05.serviceが04:22から単一GPUで実行中と確認。元3実験は再実行しない。追加キューはtoken削除AA134/ST86→q2l速度dev156→注意量対照4セル。新しい結果の効果値・summaryは閲覧していない。件数と失敗のみ確認。

## Token解析器の修復（計画へ合わせる変更）

独立静的監査で、計画が指定したblock/dropの二択ロジット差（margin）の誤差0.02超の件数でなく、各選択肢logitの最大差を数えていたことを発見。共通シフトでも後者は大きくなる。n_margin_abs_error_over_0_02とmax_margin_abs_error_natを計画どおりに計算し、選択肢logit自体の差は明示的なdiagnostic別フィールドへ分離。閾値/主指標/対象/削除位置/ヘッドは変更しない。

新helper token_accuracy_validation.pyは全220本を先に検証：固定split、AA134/ST86全cohort、meta/同model config/index/model_utils hash/runtime/runner source SHA一致、元参照/新shardの重複・失敗・不正行・不完全行・非有限値拒否、1152トークン削減、2択argmax/ロジット差と記録の一致、条件順の元index保持を確認してから解析器へ返す。保存済み通常marginとの0.01nat gateは維持。

pooledの±.05、paired bootstrap90/95%・seed0/20000、McNemar exactはそのまま。タスク別は計画どおり記述に限定し、追加のtask別McNemar pは出さない。旧参照ファイルhash、runtime/model hash、runner/analyzer SHAを安全な集計へ残す。

## 検証

人工の220例でcomplete受理、ST未完拒否、旧duplicate拒否、新duplicate/非有限/誤ったargmax/条件順違反/failure/meta違反拒否、共通logit shift.03だがmargin差0の区別を5テストで検証、すべてPASS。実際の未完loop値を使ったテストや効果計算はなし。py_compile PASS。別agentが修復案を旧コード/計画と照合し、重大欠陥なし。スキーマv2へ明示。

実行中のGPU runnerとbash queueは変更していない。これからキューが呼ぶ解析器だけを差し替える。結果を見ての修正ではなく、効果を未開封のまま計画とコードのずれを修復した。

## 注意量対照の監査

独立監査でresume metadataと統合検証が弱いことも発見。対照集合/上位10/解析基準は凍結のまま、将来実行前に検証を強める修復案を別担当が準備中。controlは注意量の完全一致ではなく同層同数の高注意頭で、q2l平均注意量約90%、v2q約119%。仮に優位でも『注意量だけでは説明できない』と一般化せず、今回の対照との比較に限定する。これは指標や採否基準の変更ではなく解釈の範囲を守ること。

## Slidesの継続監査

ClaudeのKtAb1yCUGchlZQの全34ページをrootも標準画像で確認。以前のWTy版の5/11のはみ出しは、画像差替え後の実寸を読み戻さず旧sizeを基にtransformを設定したrootの不備。修正版の位置/sizeを維持する。今後の差替えは実寸のlive read後に等比配置する。

追加の本文修復：11の単調性に見える題を固定10の結論へ、13にp=.079がスコア差のずれの演技単位検定と明記、25変更中19は通常2番目群で新規16と明示。16の注意量対照は未実施案から実行待ちへ（元head再選抜ではない）。33noteの参照先32→31を補正。修正後の該当ページ描画と最終レビュー記録は残作業。

### 旧参照の固定ハッシュも検証

新しい効果を未閲覧のまま、公開済み主解析artifactのSHA自体を固定し、そのprovenanceの旧rawファイルSHAへ一致することも必須にした。現在のmutable旧ファイルに依存して参照が変わることを防ぐ。人工の旧hash不一致拒否テストを追加、計6テストPASS。主指標・閾値は同じ。
