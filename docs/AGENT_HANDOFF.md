# AGENT_HANDOFF — Codex / Claude 共有の現在地(必ず最初に読む)

最終更新: 2026-12-05(更新した agent と日時を末尾の「更新履歴」にも追記すること)
状態確認: `bash scripts/mtf_v2/handoff_check.sh`(git・実行中ジョブ・GPU・この文書の鮮度を表示)

## 1. 目的と枠組み
- 熊本大学 卒論。動画 VLM(Map the Flow, ICLR 2026)の再現と拡張。公式 LLaVA-NeXT-7B-Video-FT・公式コードを使う。
- ローカル(RTX 5070 Ti 16GB)は探索・dev のみ・参考値。test 分割はWSLで1回評価する（2026-12-03ユーザー指示）。
- 作業ブランチ: `local-mtf-5070ti-20261121`、worktree `~/res_mtf_local`。計画と結果の正本: `experiments/2026-11-18_new_research_plan_map_the_flow.md`。
- 環境: Python `~/external/mtf-venv/bin/python`、公式コード `~/external/map-the-flow-fast`、分割 `scripts/mtf_v2/tvbench_split_v1.json`。出力 `~/external/mtf_v2/outputs/`、ログ `~/external/mtf_v2/logs/`(リポジトリ外・git 管理外)。

## 2. 現在の結論（2026-12-05更新。testとdevは各項目に明記）
- **q2l速度dev156完了**: 元95＋再開61、全件/条件/no-op parity/独立集計一致。通常中央値1.247秒、上位10は対応差平均+.155[+.147,+.167]秒、別探索M1は+.059[+.031,+.113]秒。通常からの高速化なし。WSL再起動/allocated>16GiBで時間は参考。experiments/2026-12-05_q2l_timing_result.md。
- **動画トークン削除test220完了**: 通常134→削除133正答、差−.455pt、90%CI[−1.364,0]ptで固定±5pt内。回答219/220一致。遮断/削除回答220/220一致だがmargin誤差>.02が3本（最大.02837）、完全一致ではない。通常1.3568→削除.6999秒、対応差−.6569[−.7315,−.5976]秒。WSL16GiB超allocatorの参考値、演技重複/test再利用。独立再計算一致。experiments/2026-12-05_token_drop_accuracy_result.md。
- **固定順位ヘッド数dev156本完了**: k0〜10変更本数62,62,52,54,51,36,36,25,23,13,6／156。通常/full/5/10回答parity全件一致、全k tie0、独立監査一致。最小性の主張なし。11とnotesへ反映。experiments/2026-12-05_head_count_result.md。
- **動画トークン削除dev8本完了**: 各3反復、通常/削除の回答24/24一致、正答3/8。通常1.690946秒→削除1.096402秒、対応差−.594545[−.694562,−.444844]秒、約35.2%短縮（N8探索、5+3中断跨ぎ）。選択肢差誤差.01105nat、全語彙差.06607は旧.05基準を超過。事後改訂前の不合格は維持。当時は一般精度維持未確認、後続test220結果は上記。
- **順序追試完了**: q2l AA134/ST86、重複・失敗0、独立実装監査一致。入替順Yは+1.941[1.723,2.162]/+1.123[.946,1.318]nat、Holm2両方p<.001。回答変更55→7/134、23→9/86。意味判断回復と位置バイアス打消しは識別できず、元test再利用・AA演技重複の限界維持。experiments/2026-12-05_order_swap_followup.md。
- **固定testの主解析は完了**（4条件とも上位10の復元が同層無作為より通常のロジット差に近い。q2l AA 1.599 [1.410,1.791] nat、q2l ST 1.397、v2q AA 0.238（小）、v2q ST 0.686、全てHolm p<.05）。Claudeが独立再計算で一致を確認。詳細 experiments/2026-12-04_heldout_primary_analysis.md、集計 results/mtf_heldout_primary_20261204.json。再解析・条件変更はしない。
- 17:21 JST Codex: 中間発表35ページを画像で全件目視。構造チェック0。3枚目の映像説明・出典を13→16ptへ改善し、補正・入力・出典を維持して再描画確認。Driveファイル名も表紙と一致。注意量対照反映後の最終全件確認は未実施。詳細 experiments/2026-12-05_slide_visual_audit_codex.md。
- 中間発表は本編16＋補足16＋参考文献1＋非表示2の35ページ（12/5修正中）。補足31へ固定test220正答率、32へmatplotlib生成の220本計時図・ノートを反映。新2ページと更新した補足34の画像は確認済み、全35ページ最終描画は注意量対照反映後。モデル名・TVBench・Map the Flow、演技重複、位置群の限界を本編に明記。順序追試は12/14/15/16と補足30、トークン削除は補足31/32。最終描画はheadcount完走後。
- 以下は既存開発結果の記録。独立testの証拠ではない。
- 末尾への経路 q2l(層15–24)と質問←映像 v2q(層5–19)に有効ヘッド上位10を確認(既存開発評価集合で +0.804 / +0.511 nat、層一致無作為・必要性・ST 転用も支持)。
- 遮断すると答えは「2番目に書かれた選択肢」に偏る(Bではなく位置の偏り)。順序を入れ替えると精度は偶然水準に近づく(記述のみ)。
- q2l の上位10は最小でも一意でもない(5ヘッドで十分基準を満たす集合が2つあるが top10 より劣る)。v2q は3–4ヘッドで30–40%しか戻らない。
- 回避経路(detour)仮説は経路パッチングで不支持(ST 6本)。
- フレーム間 ff × AA: 主解析不支持(+0.065 [−0.060,+0.190])。ST は規則上支持だが小さく探索的。→ ff は「確認できるヘッドなし」で閉じた。
- q2l 速度計測（AA dev 8本×各3反復）完了。中央値は標準1.270、no-op 1.267、上位10 1.414、M1 1.293 s。M1−上位10の対応差 −0.125 s。標準からの高速化は観測されず。
- 動画→末尾の単独遮断・v2q同時遮断の AA dev 24本完走。直接単独の回答変更0/24、主交互作用 −0.018 [−0.068,+0.037] nat。陽性対照の方向付き基準が未達で、補完経路の有無は未確定。
- v2q 上位4の全6ペア、AA dev 16本×2順完走。平均交互作用 −0.087 [−0.133,−0.037] nat、全遮断の陽性対照 −1.204 [−2.034,−0.418] nat。固定した4候補では平均的に効果が足し算より小さかった。
- q2l位置の復元診断（AA dev 12本×4並び）完走。第2位置の選択は全遮断46/48、上位10復元30/48（対応減少33.3ポイント [20.8,45.8]）。正答は各26/48。スライドに別の既存実測例と今回の集計を掲載。
- 制約: 選抜指標（通常回答側のロジット差の変化）は位置の偏りの影響を受ける。greedy探索は一意性を与えない。testの主解析は完了。

## 3. 次にやること（優先順）
0. **まず読む: experiments/2026-12-04_codex_handoff_review.md**（Claude→Codex、中間発表の修正点一覧）。最重要: 本編にモデル名・データ名・元論文名がない／動作testは演技単位で独立でない（76/134本が開発と同じ演技の別カメラ。q2lは保たれ、v2qは弱い）。
1. 10分の通し練習。スライドは12/5にClaudeが全34ページを監査・修正済み（experiments/2026-12-05_slide_audit_claude.md）。参考文献は32枚目、演技重複28、順序追試29、トークン削除30/31。発表者ノートが台本の正本。
2. 16枚目の案①③は未実施。②注意量対照は固定した4セルを16:48からWSL単一GPUで実行中。トークン削除の固定test220は完走・監査済み、補足へ反映中。
3. トークン削除8/8・全反復完了。旧.05全語彙基準は今回も超過、12/4事後改訂の回答/選択肢差基準のみPASSと区別。速度はN8探索、詳細experiments/2026-12-05_token_drop_result.md。今回結果後の基準変更は禁止。
- 追加のヘッド・層探索を再開しない。GPUを使うときは1ジョブのみ。

## 4. 実行中ジョブ / 再開方法
- **2026-12-05 Claude開始: systemd user `mtf-n8-dec05.service`**（scripts/mtf_v2/queues/queue_n8_reinforce_20261205.sh）。順に ①トークン削除test220本 ②q2l速度dev156本 ③注意量対照test4セル。見込み約2時間。出力 ~/external/mtf_v2/outputs/{token_drop_acc_20261205,attention_control_20261205}/。計画: experiments/2026-12-05_token_drop_accuracy_plan.md、2026-12-05_attention_control_plan.md。途中の効果は読まない。再開は同じキューを再実行（削除と対照は完了分を飛ばす。q2l速度は最初から）。
- **05:23 JST Codex確認**: 05:07 WSL再起動後、q2l速度は元95＋再開61=156/156完走・独立監査済み。mtf-q2l-resume-dec05.service正常終了、GPU空。**16:48 JST 開始**: mtf-attention-dec05.service MainPID146213、固定注意量対照4セル2200forwardを単一GPUで実行中。順 q2l-AA134→q2l-ST86→v2q-AA134→v2q-ST86。出力/queue_1648.logは `~/external/mtf_v2/outputs/attention_control_20261205/`。WSL停止時は元shardを保持して `scripts/mtf_v2/queues/queue_attention_control_20261205.sh` を再実行。`done_from` が完全性/metadataを検証。完走前の効果未読。事前CPU18件/独立監査・モデル3shard hash・dev1スモークPASS。詳細experiments/2026-12-05_attention_control_validation_repair.md。詳細experiments/2026-12-05_attention_control_validation_repair.md。
- **履歴: 05:14 JST**: 05:07のWSL再起動で旧mtf-n8-dec05.serviceは消失。q2l計時は95/156件保存＋末尾切断を確認、元ファイル保全。GPUプロセスなし。残61件を新規shardへ再開。05:16 mtf-q2l-resume-dec05.service、MainPID4853。`flow_q2l_timing.py --n 156 --skip 30 --reps 1 --resume-from ~/external/mtf_v2/outputs/token_drop_acc_20261205/q2l_timing_20261205_045439.jsonl --out ~/external/mtf_v2/outputs/token_drop_acc_20261205/q2l_timing_20261205_resume_shard01.jsonl`。注意量対照はその後、検証修復中。
- **履歴: 05:02 JST Codex確認**: mtf-n8-dec05.service active、GPUはq2l速度dev156のみPID1287696。token220は完走・独立監査済み。後続注意量対照は検証修復を準備、結果未閲覧。以下の停止記録は履歴。
- **履歴: 2026-12-05 01:45には実行中ジョブなし**。mtf-resume-dec05.serviceは全キュー正常終了、ExecMainStatus0、inactive/dead、GPU compute process0。
- 順序追試AA134/ST86、token削除8/8、head-count156/156は完走・独立監査・集計公開済み。再推論しない。追加のヘッド・層探索を開始しない。
- 残作業はSlides全34ページの標準描画画像を目視監査して必要修正、最終レビュー記録とcommit/push。作業ファイル /tmp/mtf-slides-dec05/output.json（revision WTyHNGLbrpnqsg）、output-design.json、renders/。数字とnotesの反映は完了、構造チェック0。まだ全画像監査完了とは言わない。
- /tmp/mtf-slides-dec05/には図の生成/再現と監査の作業ファイル。コードはscripts/mtf_v2、集計はresults、台本はdocs/thesis_talk_track_20261205.mdへ保存。API応答には署名付きURLと画像参照があるのでGitへ収録しない。
- 12/4の21:13/21:48/23:30の停止、23:19等の再開は過去の履歴。詳細はexperiments/2026-12-04_codex_experiment_handoff.md、2026-12-04_all_experiments_stopped_2330.md、2026-12-05_experiment_resume.mdを参照。
- 30分のユーザー向け報告はこの作業中のチャットで実施。恒久的なチャット自動配信は未設定。不要な常駐監査タイマーや追加GPUジョブを起動しない。

## 5. 運用ルール(要点。詳細は AGENTS.md)
- GPU ジョブは同時に1つだけ(同時実行は約10倍遅い)。VRAM 16GB: `use_cache=False`、`empty_cache()`。ファイルキャッシュは `~/external/mtf_v2/scripts/drop_cache_user.py` で解放。
- 数値は bf16 でなく fp32 lm_head 読み出し。再現用に seed・分割・コミットを記録。
- 禁止: force-push、hard reset、生動画・注釈アーカイブ・重み・認証情報・個人情報のコミット、未実行の結果を実行済みと報告すること。メールアドレス等は外部サービスへ送らない。
- ゲートは `ASSUMED-CLEARED (pending user confirmation)` とログに残して進める。
- コミット末尾: `Co-Authored-By: <agent 名> <noreply@...>`(Claude は Claude Sonnet 5.5 の行)。
- 返答は簡潔な日本語。最新のユーザー指示は30分ごとの進捗報告。ローカルの記録とユーザーへの配信を区別し、未設定のチャット配信を設定済みと称さない。不要な定期監査は行わない。

## 6. 過去に訂正した誤り(同じ誤りを繰り返さない)
- 「Bへの偏り」は位置の偏り(2番目)だった。「遮断しても精度が落ちない」は選択肢順固定の見かけだった。
- スワップ試験の所要は約30分でなく約2.5時間。答え変化率12%は失敗を過小評価する(後付け指標:元の1番目の回復率)。
- 後付け・記述的な分析は必ずそう明記する。事前固定の検定と混ぜない。

## 7. 引き継ぎ手順(両 agent 共通・必須)
**開始時**: ① この文書 → ② `AGENTS.md` → ③ 上記ログ末尾 → ④ `bash scripts/mtf_v2/handoff_check.sh`。ユーザーの直近の依頼と矛盾する記述があればユーザー優先。
**実験・解析が終わるたび(同じ応答内で)**: ① `experiments/` のログに結果を追記 → ② この文書の §2(結論)・§3(次)・§4(実行中)を更新 → ③ 更新履歴に1行 → ④ スコープを絞って commit/push(この文書とログを同じコミットに) → ⑤ `handoff_check.sh` で鮮度警告が出ないことを確認。
**開始したジョブ**: 起動時に §4 へコマンドと再開手順を書く(終われば消す)。
**agent 固有の記憶**(Claude の `~/.claude/.../memory`、Codex のセッション)に頼らない。再開に必要な事実はすべてこの文書かログに置く。

## 更新履歴
- 2026-12-03 Claude: 初版作成(Claude 側メモリの内容を移植、queues/ と handoff_check.sh を追加)。

- 2026-12-03 Codex: q2l の既存マスク方式の速度計測を開始。ファイルキャッシュは計測区間の外で定期解放。
- 2026-12-03 Codex: q2l 速度計測完了、no-op および既存の回答マージンと照合。
- 2026-12-03 Codex: 動画→末尾の遮断診断完了。続けて v2q ペア復元を開始。
- 2026-12-03 Codex: v2q ペア復元を完了。遮断フック、件数、既存のマージン、集計を確認。

- 2026-12-03 Codex: q2l の選択肢位置偏りが上位10の復元で緩和するかを測る12本の開発用GPU実験を開始。
- 2026-12-03 Codex: q2l位置バイアス復元診断を完了し、既存値との独立照合とスライドの実例追加を実施。

- 2026-12-03 Codex: 未使用testの全220動画・2経路の拡大評価キューをWSLで開始。

- 2026-12-03 Codex: 初回バックグラウンド起動失敗を確認し再開。devスモーク1/1完了後、q2l AA testモデルロードへ進行。スライド本編12＋補足3へ再構成、全15画像・ノート確認。途中testの効果は未解析。

- 2026-12-04 Codex: 前日の停止を解除し、完全な35レコードと条件を検証して同じ設定で再開。

- 2026-12-04 Codex: 中間発表を再改善。実測例を全体比較より前へ移動、主結果のAA2経路とST転用を整理、主解析の効果・補正区間を画面へ戻した。全15画像を確認。GPU再開キューは継続監視。

- 2026-12-04 Codex: 中間発表のグラフをmatplotlib生成画像に差替え。既存JSONLから再集計、生成コードは build_thesis_slide_figures.py。本文20–26pt中心に削減し、元論文→経路→ヘッド検証→経路差の結論を軸に再編集。testの途中結果は使用せず。

- 2026-12-04 Codex: systemd user mtf-followup-dec04.serviceを開始。既存GPU PID935464終了後、残3cohortを実行し、完走確認後に動画トークン削除を計測。mtf-progress-dec04.timerで30分ごとの完了数記録。スクリプトは /tmp/mtf-token-drop-20261204、ログはprogress_history.jsonl。チャット自動通知ツールは無く未設定。

- 2026-12-04 Codex: スライド再評価へ対応。原論文出典フッター、STの全遮断・上位10・ランダム、AA/STの主解析4区間を画面に明記。3/6/7をmatplotlib図化、12/78動画の範囲と限界を明示、参考文献追加。全15画像を確認し重なりを修正。主結果は画面から読み直し検証。

- 2026-12-04 Codex: スライドのタイトルを短く統一、本文の太字・装飾色・画面フッター・リンクを削除。グラフをグレー基調で再生成。全15画像と最終のタイトル・注記を確認。数値と補正区間は保持し、出典は参考文献・ノートに集約。

- 2026-12-04 Codex: 白黒化は過剰として訂正。参考デッキ1YO6t8Y4Z8FTrKrtwI_4H3VI_ElKiuOCiv3UB1cDRH2sの実画像から、青=復元/情報伝達、赤=遮断/誤答、灰=対照の役割へ調整。元テンプレートの下部罫線・ロゴを覆っていた白図形を削除し、中央見出しの書式を復元。グラフは同じ保存値から再生成。

- 2026-12-04 Codex 04:37 JST: goalに沿ってスライドを再改善。図のはみ出し・白背景による文字欠け・注記と罫線の衝突を修正。モデル条件・ヘッド定義・原論文出所を補完し、全15ノートに要点と想定質問を記載。最終revision hXa-fr2Ez--1hAを全画像・独立視覚/科学監査で確認。回答変更数と主解析4区間を再計算し一致、6図を再生成して画素一致。詳細はexperiments/2026-12-04_slide_quality_review.md。testはq2lST進行中、未完了効果を資料へ流用せず。

- 2026-12-04 Codex 15:57 JST: 定期報告がローカル記録のみでチャットへ未配信だったことを確認。監視がtoken_drop_queuedを常にtrueとする欠陥を修正し、systemdの実状態・失敗・成功件数・未設定の配信を表示。test全4条件完了、後続token-dropは07:17に数値一致ゲートで停止していた。監視CPU回帰チェック実施。詳細はexperiments/2026-12-04_reporting_failure.md。

- 2026-12-04 Codex 17:11 JST: 32枚版の全画像・科学的表現を監査し、自己評価文書と再現可能な図生成コードを追加。許可された3コマのみSlidesへ掲載。動画削除の失敗1本を局所診断して不合格を再現、閾値不変。test4条件の完全性を確認し、事前解析との実装不整合を修復中。チャット自動配信は未設定。

- 2026-12-04 Codex 17:21 JST: test効果の閲覧前に事前規定の解析器を実装・独立監査GO。未規定のbootstrap詳細/tie処理を解析時固定として明記。統計効果は未計算のままコードと計画を先に共有。

- 2026-12-04 Claude: 固定test主解析の出力（Codexが実行、未記録）を独立再計算で確認して記録。中間発表スライドを直接修正（experiments/2026-12-04_slide_final_revision.md）。

- 2026-12-04 Claude: 中間発表を再修正（表への置換、14枚目を8コマの切り出しに変更、表記統一）。詳細は experiments/2026-12-04_slide_final_revision.md。未決：Drive一時ファイル tmp_slide14_frames_20261204 の削除可否、通し練習、今後の予定の有無。

- 2026-12-04 Claude: 直近結果を確認（新規推論なし）。動画トークン削除は文章計画の基準（回答一致・margin差0.02）とコードの追加基準（logit最大差0.05）が食い違う。判定は不合格のまま。原本は ~/external/mtf_v2/outputs/token_drop_20261204/ に退避。詳細 experiments/2026-12-04_token_drop_diagnosis.md。

- 2026-12-04 Claude: ユーザー指示で順序入れ替え追試とトークン削除再測定を事前固定し開始（開発1本の一致確認済み）。

- 2026-12-04 Claude: ユーザー指摘で中間発表を再構成（図化、短い題、10個の根拠を明記、本編22枚）。順序入れ替え追試は実行中。追試結果が出たら17–22枚目の記述を見直す。Drive一時ファイルは2件（tmp_slide14_frames_20261204、tmp_slide_figures_20261204_v2）、削除は確認待ち。

- 2026-12-04 Codex: 4260ff7の引き継ぎ指摘を受けスライドを修正中。演技重複/通常位置別変更を保存出力から独立検算し一致。消失していた順序追試と待機キューを既存出力から再開、稼働を確認。

- 2026-12-04 Codex 23:30 JST: 全実験停止指示を実行。orderswap/headcountサービス停止、実験・待機キュープロセスおよびGPU compute processがないことを確認。再開は新たな利用者指示まで禁止。詳細 experiments/2026-12-04_all_experiments_stopped_2330.md。

- 2026-12-05 Codex 00:57 JST: 再開指示を受け停止出力とCUDAを確認。token再開のみのコード変更をCPUテスト・独立監査、旧5本を保持する新規shard方式で残り3本、続けて既存順位のヘッド数実験を準備。閾値・指標・順位は変更しない。詳細experiments/2026-12-05_experiment_resume.md。

- 2026-12-05 Codex 01:04 JST: 順序追試AA134/ST86の完全性と独立再計算一致を記録、集計のみ公開。Slides12/14/15/16と補足30へ反映、13の位置群/指標混同を修正。最終描画監査はheadcount完走後。

- 2026-12-05 Codex 01:11 JST: token削除8本×3反復の完走・全反復ゲートと独立再計算を確認。旧全語彙基準超過を明記し、集計とコードを公開。補足31/32へ方法/時間/限界を反映。headcountは単一GPUで継続、途中効果は未閲覧。

- 2026-12-05 Codex 01:28 JST: head-count95/156、途中効果未読。モデル3shard現在bytesをローカルdownload etagと照合一致（過去run/remote由来の独立保証ではない）。Slides34ページの最終11更新/全画像監査が残る。作業ファイルと次手順はexperiments/2026-12-05_experiment_resume.md末尾。

- 2026-12-05 Codex 01:37 JST: Knockout図の因果対角blockを修復、独立監査で方向/10セル一致。Slides5を更新。head-countは未完、効果未読を維持。

- 2026-12-05 Codex 01:45 JST: head-count156/156完走、通常/full/top5/top10回答一致・全tie0、独立監査一致。11へ全kを反映、集計公開。全実験キュー正常終了。全34ページ画像監査を実行中。
- 2026-12-05 Claude: 全34ページを監査し修正（画像はみ出し・重なり・平易化・順序）。詳細 experiments/2026-12-05_slide_audit_claude.md。
- 2026-12-05 Claude: ユーザー指示でN=8の2件の本数拡大と注意量対照を事前固定して開始。

- 2026-12-05 Codex 04:39 JST: 再開後の新計画とmtf-n8-dec05稼働を確認。新loop効果未閲覧。token解析器の0.02対象を計画通りmargin誤差へ修復、全220先行完全性/metadata/有限値検証と5人工テスト・独立監査PASS。GPU runner/queueは変更なし。注意量対照の検証修復を別担当が準備。Slides最新34画像を確認し本文を一部明確化。詳細experiments/2026-12-05_reinforcement_validation_repair.md。

- 2026-12-05 Codex: token大標本の旧参照を公開済み主解析artifactの固定SHAとraw入力SHAへ照合する検証も追加、人工テスト6件PASS。新loop効果は未閲覧。

- 2026-12-05 Codex 05:08 JST: token削除test220完走・旧baseline parity・独立集計一致を確認。−.455pt/90%CI固定±5pt内だが遮断とのmargin誤差>.02が3本。集計のみ公開。q2l速度156本を単一GPUで継続。詳細experiments/2026-12-05_token_drop_accuracy_result.md。

- 2026-12-05 Codex 05:16 JST: WSL再起動でq2l速度計時が95件後に停止。未完の効果未読、元shard保持。元cohort index・回転・warmupを保つ新規shard再開パッチをCPU7件と独立監査で確認。残61件を単一GPUで再開予定。詳細experiments/2026-12-05_q2l_timing_resume.md。

- 2026-12-05 Codex 05:16 JST: q2l速度計時の残61件をmtf-q2l-resume-dec05.serviceで再開。元shardは保全。

- 2026-12-05 Codex 05:17 JST: Slides補足31/32へtoken削除test220の正答率・時間・数値差限界を反映。matplotlib図コード保存、更新2画像を目視。全35画像の最終確認は注意量対照結果の反映後。詳細experiments/2026-12-05_token_accuracy_slide_update.md。

- 2026-12-05 Codex 05:20 JST: q2l速度の元95＋再開61を完走後にのみ照合・マージする監査器を追加。CPU8件通過、効果未読。

- 2026-12-05 Codex 05:22 JST: q2lマージ監査器の分割/順位ハッシュを固定、人工テスト8件PASS。

- 2026-12-05 Codex 05:25 JST: q2l速度dev156完走、元95+再開61の完全性/no-op/独立再計算一致を確認。mask復元は通常より+.155秒（上位10）。集計のみ公開、次は注意量対照4セル。詳細experiments/2026-12-05_q2l_timing_result.md。

- 2026-12-05 Codex 16:44 JST: 長い中断後に再確認、注意量対照は未開始・GPU空。独立監査の検証不備を効果未閲覧で修復、CPU18件PASS。現在モデルconfig/index/重み3shardを固定hashと照合一致。スモーク後4セルを開始。詳細experiments/2026-12-05_attention_control_validation_repair.md。

- 2026-12-05 Codex 16:46 JST: 非表示補足34をヘッドmask速度dev156の実測に更新、画像で重なり・可読性を確認。詳細experiments/2026-12-05_token_accuracy_slide_update.md。

- 2026-12-05 Codex 16:48 JST: 注意量対照dev1スモーク1/1成功、固定test4セルをmtf-attention-dec05.serviceで開始。単一GPU/完走前効果未読。詳細experiments/2026-12-05_attention_control_validation_repair.md。

- 2026-12-05 Codex 17:21 JST: 中間発表35ページの画像監査、3枚目の可読性修正と再描画、ファイル名整合を記録。注意量対照の結果は未追加。
