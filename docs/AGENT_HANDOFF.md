# AGENT_HANDOFF — Codex / Claude 共有の現在地(必ず最初に読む)

最終更新: 2026-12-08(更新した agent と日時を末尾の「更新履歴」にも追記すること)
状態確認: `bash scripts/mtf_v2/handoff_check.sh`(git・実行中ジョブ・GPU・この文書の鮮度を表示)

## 1. 目的と枠組み
- 熊本大学 卒論。動画 VLM(Map the Flow, ICLR 2026)の再現と拡張。公式 LLaVA-NeXT-7B-Video-FT・公式コードを使う。
- ローカル(RTX 5070 Ti 16GB)は探索・dev のみ・参考値。test 分割はWSLで1回評価する（2026-12-03ユーザー指示）。
- 作業ブランチ: `local-mtf-5070ti-20261121`、worktree `~/res_mtf_local`。計画と結果の正本: `experiments/2026-11-18_new_research_plan_map_the_flow.md`。
- 環境: Python `~/external/mtf-venv/bin/python`、公式コード `~/external/map-the-flow-fast`、分割 `scripts/mtf_v2/tvbench_split_v1.json`。出力 `~/external/mtf_v2/outputs/`、ログ `~/external/mtf_v2/logs/`(リポジトリ外・git 管理外)。

## 2. 現在の結論（2026-12-05更新。testとdevは各項目に明記）
- **固定注意量対照test4セル完了・独立監査一致**: 同層高注意量の別10ヘッド復元と選抜10を比較。通常ロジット差からの絶対ずれの差（高注意−選抜）は q2l-AA +1.344[1.169,1.515]、q2l-ST +1.237[1.048,1.430]、v2q-AA +0.282[0.062,0.501]、v2q-ST +0.736[0.524,0.951] nat。各Holm4 p<.05。全440レコード、欠損/重複/失敗0、旧通常/full/top10 parity最大0。独立再集計一致。q2l回答変更はAA選抜7/高注意48、ST選抜10/高注意27。事後解析・同じtest再利用・注意量は完全一致せず（q2l対照約90%、v2q約119%）。v2q対照は無作為よりよい挙動を示さず、意味判断の回復は不明。experiments/2026-12-05_attention_control_result.md。
- **q2l速度dev156完了**: 元95＋再開61、全件/条件/no-op parity/独立集計一致。通常中央値1.247秒、上位10は対応差平均+.155[+.147,+.167]秒、別探索M1は+.059[+.031,+.113]秒。通常からの高速化なし。WSL再起動/allocated>16GiBで時間は参考。experiments/2026-12-05_q2l_timing_result.md。
- **動画トークン削除test220完了**: 通常134→削除133正答、差−.455pt、90%CI[−1.364,0]ptで固定±5pt内。回答219/220一致。遮断/削除回答220/220一致だがmargin誤差>.02が3本（最大.02837）、完全一致ではない。通常1.3568→削除.6999秒、対応差−.6569[−.7315,−.5976]秒。WSL16GiB超allocatorの参考値、演技重複/test再利用。独立再計算一致。experiments/2026-12-05_token_drop_accuracy_result.md。
- **固定順位ヘッド数dev156本完了**: k0〜10変更本数62,62,52,54,51,36,36,25,23,13,6／156。通常/full/5/10回答parity全件一致、全k tie0、独立監査一致。最小性の主張なし。11とnotesへ反映。experiments/2026-12-05_head_count_result.md。
- **動画トークン削除dev8本完了**: 各3反復、通常/削除の回答24/24一致、正答3/8。通常1.690946秒→削除1.096402秒、対応差−.594545[−.694562,−.444844]秒、約35.2%短縮（N8探索、5+3中断跨ぎ）。選択肢差誤差.01105nat、全語彙差.06607は旧.05基準を超過。事後改訂前の不合格は維持。当時は一般精度維持未確認、後続test220結果は上記。
- **順序追試完了**: q2l AA134/ST86、重複・失敗0、独立実装監査一致。入替順Yは+1.941[1.723,2.162]/+1.123[.946,1.318]nat、Holm2両方p<.001。回答変更55→7/134、23→9/86。意味判断回復と位置バイアス打消しは識別できず、元test再利用・AA演技重複の限界維持。experiments/2026-12-05_order_swap_followup.md。
- **固定testの主解析は完了**（4条件とも上位10の復元が同層無作為より通常のロジット差に近い。q2l AA 1.599 [1.410,1.791] nat、q2l ST 1.397、v2q AA 0.238（小）、v2q ST 0.686、全てHolm p<.05）。Claudeが独立再計算で一致を確認。詳細 experiments/2026-12-04_heldout_primary_analysis.md、集計 results/mtf_heldout_primary_20261204.json。再解析・条件変更はしない。
- 中間発表の現行版は本編21＋補足区切り1＋補足18の計40ページ、Google Slides revision `QmDIQnxx7piyIA`。2026-12-08に共通Matplotlib図を再調整し、本編6・7・8・13・14・16・17・20・21の画像幅を7.8M EMU・左端0.67M EMUに揃え、軸・曲線・信頼区間・灰点線と文字を太く大きくした。補足の元22・23・28・29・31・33・34・36図も更新し、信頼区間2図を拡大。全40ページを画像確認し、7と補足33の説明文字が図で隠れる問題を修復して再確認。区切り後の右下番号23〜40も実ページに合わせた。数値の変更、新規推論なし。42%結果は7枚目、自分の遮断結果は8枚目、選抜10だけの遮断62/156は13枚目、主結果は14枚目。時間配分は825秒＋切替45秒＝14分30秒の計画で発声未測定・実機投影未実施。詳細 `experiments/2026-12-08_slide_legibility_revision.md`。
- 2026-12-06 CPU監査: 現行TVBench分割はAA開発186＋test134=全320、ST開発99＋test86=全185で未割当なし。AA test76/134が開発と同じ演技の別視点。固定testは既に複数回利用済みで、既存群を組み直しても新規独立確認にならない。ST演技識別は未確定。スライドと並行する新規GPU確認実験は開始しない。experiments/2026-12-06_parallel_experiment_feasibility.md。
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
0. 本編21枚の通し練習と実機投影での可読性確認。発表者ノートが詳細台本、docs/thesis_talk_track_20261207_15min.md は配分表（825秒＋切替45秒、発声未測定）。
1. 現行40ページは画像・構造を確認済み。発声・投影で追加の具体的な欠陥が見つかった場合のみ修復する。高注意量対照は補足33（区切り後の実ページ34）の事後比較として保持し、内容判断と位置偏りを分けたと主張しない。
2. 次の確認実験は現在のTVBench分割には未使用動画がないため保留。新たな演技単位で独立な群と、内容判断と位置の偏りを区別する事前固定設計が得られてから着手する。STは演技ID対応資料を確認する。
3. トークン削除8/8・全反復完了。旧.05全語彙基準は今回も超過、12/4事後改訂の回答/選択肢差基準のみPASSと区別。速度はN8探索、詳細experiments/2026-12-05_token_drop_result.md。今回結果後の基準変更は禁止。
- 追加のヘッド・層探索を再開しない。GPUを使うときは1ジョブのみ。

## 4. 実行中ジョブ / 再開方法
- **履歴: 2026-12-05 Claude開始: systemd user `mtf-n8-dec05.service`**（scripts/mtf_v2/queues/queue_n8_reinforce_20261205.sh）。順に ①トークン削除test220本 ②q2l速度dev156本 ③注意量対照test4セル。見込み約2時間。出力 ~/external/mtf_v2/outputs/{token_drop_acc_20261205,attention_control_20261205}/。計画: experiments/2026-12-05_token_drop_accuracy_plan.md、2026-12-05_attention_control_plan.md。途中の効果は読まない。再開は同じキューを再実行（削除と対照は完了分を飛ばす。q2l速度は最初から）。
- **17:48 JST Codex完了**: mtf-attention-dec05.serviceは終了コード0で停止、q2l-AA134/ST86・v2q-AA134/ST86全件。新raw4件/旧参照の検証・parity最大0後に解析。独立監査一致。結果・限界はexperiments/2026-12-05_attention_control_result.md。GPUの後続ジョブは起動していない。
- **履歴: 05:14 JST**: 05:07のWSL再起動で旧mtf-n8-dec05.serviceは消失。q2l計時は95/156件保存＋末尾切断を確認、元ファイル保全。GPUプロセスなし。残61件を新規shardへ再開。05:16 mtf-q2l-resume-dec05.service、MainPID4853。`flow_q2l_timing.py --n 156 --skip 30 --reps 1 --resume-from ~/external/mtf_v2/outputs/token_drop_acc_20261205/q2l_timing_20261205_045439.jsonl --out ~/external/mtf_v2/outputs/token_drop_acc_20261205/q2l_timing_20261205_resume_shard01.jsonl`。注意量対照はその後、検証修復中。
- **履歴: 05:02 JST Codex確認**: mtf-n8-dec05.service active、GPUはq2l速度dev156のみPID1287696。token220は完走・独立監査済み。後続注意量対照は検証修復を準備、結果未閲覧。以下の停止記録は履歴。
- **履歴: 2026-12-05 01:45には実行中ジョブなし**。mtf-resume-dec05.serviceは全キュー正常終了、ExecMainStatus0、inactive/dead、GPU compute process0。
- 順序追試AA134/ST86、token削除8/8、head-count156/156は完走・独立監査・集計公開済み。再推論しない。追加のヘッド・層探索を開始しない。
- 現行Slides revision `QmDIQnxx7piyIA` は40ページ（本編21、区切り1、補足18）。全画像目視と変更図の原寸確認を実施し、独立監査の配置指摘と補足ページ番号を修復。既存実験値は前版から不変。発表者の通し練習と実機投影確認が残る。一時作業画像は再開根拠にしない。
- 図の生成コードはscripts/mtf_v2/build_thesis_accessible_figures.py、安全な図とmanifestはresults/figures/mtf_thesis_dec07/、台本はdocs/thesis_talk_track_20261207_15min.md。API応答には署名付きURLと画像参照があるためGitへ収録しない。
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

- 2026-12-05 Codex 17:52 JST: 注意量対照4セル全件・旧parity最大0、独立監査一致。事後解析と注意量不一致の限界を記録。GPUキュー終了。Slides反映を次に行う。
- 2026-12-06 Codex 02:11 JST: 注意量対照を反映したSlides36ページの前作業画像監査と、同一revisionのライブ照合・独立の科学/構造監査を記録。10分の発声練習は未実施。同時に固定TVBench分割の全件使用とAA演技重複をCPUで再確認し、新規独立群がないためスライドと並行するGPU実験を見送った。詳細 experiments/2026-12-06_attention_slide_final_review.md、2026-12-06_parallel_experiment_feasibility.md。
- 2026-12-07 Codex: 中間発表を本編13・総37ページに再構成。データ生成4図、初学者向け用語と流れ、選抜10だけ遮断の62/156、正答との区別を前面化。元テンプレートを保持し全画像・ノート・ページ番号・構造チェックを確認。独立の数値/図コード/本文監査の指摘を修復。詳細 experiments/2026-12-07_slide_accessibility_revision.md。
- 2026-12-07 Codex: 15分発表指定に合わせ本編19・総37ページへ再構成。元論文の42%結果と自分の経路結果を5・6枚目、ヘッド主結果を11・12枚目に配置。選んだ1例、ヘッド数曲線、別実験の動画削除を追加。全37ページの画像、番号、ノートを確認。時間配分は14分30秒計画で発声未測定。詳細 experiments/2026-12-07_fifteen_minute_slides.md。
- 2026-12-07 Codex: 現行19枚版を旧評価に照らして再修正。6枚目の支持判定と棒の違い、7枚目の元論文との差、13枚目の条件付き例、14枚目の遮断/復元方向、17–18枚目の用語と評価群、19枚目の結論を明確化。全37ページを画像で再確認し、折返しを修復。新実験なし。詳細 experiments/2026-12-07_beginner_slide_refinement.md。
- 2026-12-07 Codex: 元論文の注意遮断と層選択を5・6枚目へ図示し、本編21・総39ページへ改訂。題と不自然な対比を整理、全39ページを画像・ノート・番号で確認。15分配分表を更新。研究内容を厳しく評価し、ヘッドによる通常回答の再現は卒研の強みだが、意味判断の同定と独立演技での確認が不足と記録。新実験なし。詳細 experiments/2026-12-07_paper_method_slide_revision.md。
- 2026-12-07 Codex: ユーザー指摘で新規5・6枚目の図を再設計。幅と高さ、図内文字を拡大し、説明文を整理。最終revision auur8CkrBMFexg の全39画像と5・6原寸を確認。結果数値・標本は変更せず。詳細 experiments/2026-12-07_slide_image_scale_revision.md。
- 2026-12-07 Codex: ユーザー指摘で5・6枚目の図をデッキの白地・細線・青の強調に統一。層範囲図はMatplotlibで再生成し、画像を大きく保ったまま4・7枚目に近い余白へ配置。最終revision v8slrfn5OLMtqw の全39画像と5・6原寸を確認。詳細 experiments/2026-12-07_slide_visual_consistency.md。
- 2026-12-07 Claude: 自由記述(open-ended)拡張の準備。元論文 App. B.1(選択肢なし・文の続き・モデル自身の最大確率トークンの相対確率変化、正解ラベル不要)に合わせた単一トークン版の runner/analyzer/テストを実装(scripts/mtf_v2/{flow_open_ended,open_ended_io,analyze_open_ended,test_open_ended}.py、CPU6件通過、GPU スモーク n=2 完走)。パイロット所見: scope=question では全遮断でも主指標がほぼ動かず(肯定的対照が成立しない可能性)、中断。本実験は未実行、既存多肢選択とのパリティ確認が次。出力 ~/external/mtf_v2/outputs/open_ended_20261207/。詳細 experiments/2026-12-07_open_ended_extension_plan.md。
- 2026-12-07 Codex 22:00 JST: スライド5・14・21を修正。5は遮断の操作と固定した回答の確率比較を明示。14は既存test集計を再描画して目盛りと説明の重なりを解消。21は結果・課題・次を整理。Google Slides revision iCmuG1VuDSE88A の全39ページ画像を確認し、5・14・21は原寸とノートを照合。新規推論・結果変更なし。詳細 experiments/2026-12-07_slide_5_14_21_revision.md。
- 2026-12-08 Claude: ユーザー指示で自由記述拡張の選抜ジョブ(flow_open_ended_loo.py, 動画→末尾・層9–23・選抜用30本)を約13.5/30本で停止(記録7182行、未完・選抜は未実施、再開は --done_from で可)。実行済み: 開発用20本×4設定、層×経路地図20本、MC パリティ3本(既存と完全一致)。結論は探索的(質問のみの範囲では全遮断でも主指標が動かず肯定的対照不成立、動画→末尾/書き出し→末尾の中間層で動く)。定期報告cronは削除。出力 ~/external/mtf_v2/outputs/open_ended_20261207/。計画 experiments/2026-12-07_open_ended_extension_plan.md(層×経路地図・停止の追記は未)。
- 2026-12-08 Claude 04:56 JST: ユーザー指示「再開して」で選抜ジョブを再開(同設定、--done_from 旧7182件、出力 loo_v2l_sel30_resume_20261208.jsonl、pid 323328)。停止時の実績は約15/30本。完了後は select_open_ended_loo.py OUT.json 旧 再開 の順で適用。test は未実行。
- 2026-12-08 Claude 05:00 JST: 上記 pid 323328 の起動は即終了(出力なし)。バックグラウンド実行で起動し直し稼働確認(pid 323503、記録出力中、同じ出力名)。このセッション終了でジョブが止まる可能性あり。その場合は再開ファイルも --done_from に足して新しい出力名で再開。
- 2026-12-08 Claude 07:45 JST: 自由記述用ヘッド選抜が完走(30/30本、14,400件)。上位10は results/open_ended_v2l_heads_20261208.json(video→末尾、層9–23)。探索的で未確認、test 未実行。次: ランナーに v2l と対照集合を追加し、集合を固定、delta_min と主解析を固定してから dev 156本。詳細は計画ログ §7。定期報告は終了。
- 2026-12-08 Claude: 利用者指示で自由記述vs多肢選択の比較を開始。解析固定 experiments/2026-12-08_format_compare_protocol.md、キュー scripts/mtf_v2/queues/queue_format_compare_20261208.sh(systemd user mtf-fmt-dec08、順: mc層地図→AA dev30→AA test→ST test→解析、見込み約10時間)。出力 ~/external/mtf_v2/outputs/format_compare_20261208/。途中の効果は読まない。中断時は flow_format_compare.py を --done_from と新しい出力名で再開。
- 2026-12-08 Claude: 追加学習(経路抑制)の計画を experiments/2026-12-08_pathway_regularization_training_plan.md に作成(未実行、別セッションへ引き継ぎ予定)。冒頭§0に実行中の形式比較ジョブの引き継ぎ手順あり。
- 2026-12-08 Claude: 追加学習は研究室サーバーで行う(利用者指示)。計画書の§5を環境移行に差し替え、学習前に NExT-QA 上で上位10ヘッドの支配性を確認する段階を追加。
- 2026-12-08 Claude: 利用者決定で追加学習の本命を経路全体の遮断(末尾→質問欄、層15–24)に変更。主対照は層0–9の同じ遮断。上位10ヘッド版は追加条件。計画書 §2/§6/§7 更新。
- 2026-12-08 Codex 16:00 JST: 中間発表の5・7・12・17・21枚目の図を共通意匠で再生成し、6・11・14・18の表現と注を修正。Google Slides revision `mahlwsSqF0gjuw` の全39ページを画像確認。元論文の相対5%基準と本研究の範囲遮断の再現範囲を照合。新実験なし。詳細 `experiments/2026-12-08_slide_visual_consistency_and_replication_audit.md`。
- 2026-12-08 Claude: 有効経路の混合実験(30:13に訂正、基準は再現の43.0%)を準備し systemd user mtf-mix-dec08 を予約(mtf-fmt-dec08 の終了後に smoke→パリティ→全320問→解析)。protocol experiments/2026-12-08_pathway_mix_protocol.md、出力 ~/external/mtf_v2/outputs/pathway_mix_20261208/。GPU スモークは未実施(キュー内で実施)。
- 2026-12-08 Claude 19時台: 利用者の訂正で混合比を 30:13(全接続に対し約30%+13%)へ変更。本実行前、予約中の mtf-mix-dec08 はそのまま(Python は開始時に読み込まれる)。
- 2026-12-08 Claude 夜: 固定ヘッドを未使用の3課題(AS/MD/OC test)で確認する実験を予約(systemd user mtf-tasks-dec08、混合実験の後、多肢選択のみ・q2l/v2qに変更(21時台の利用者指示)、約4時間、翌6時ごろ終了見込み)。protocol experiments/2026-12-08_more_tasks_protocol.md、出力 ~/external/mtf_v2/outputs/more_tasks_20261208/。GPU スモークはキュー内。
- 2026-12-08 Codex 21:10 JST: 中間発表の本編・補足17図を共通Matplotlib生成器で揃え、全39ページを描画監査。独立監査の6枚目ラベル接触を修復して原寸再確認。元データとの照合、`py_compile` 通過。新実験なし。詳細 `experiments/2026-12-08_unified_slide_chart_style.md`。
- 2026-12-08 Codex 21:35 JST: 利用者指摘に対応し図の線・文字・画像枠を拡大。本編9図の左端と幅を揃え、補足8図も更新。全40ページを再描画し、7と補足33の説明被りと補足ページ番号を修正。新実験なし。詳細 `experiments/2026-12-08_slide_legibility_revision.md`。

## 2026-12-08 22時台 (Claude) 追加解析とスライド改訂
- `experiments/2026-12-08_offset_control_result.md`: q2l 上位10復元は「A側への一律補正(事後に最良値)」より通常回答に近い(4条件すべて。127 vs 115 など)。事後・探索的。
- 利用者指摘: 最大の弱点は8フレーム(元論文の解析と同じ設定)。16フレームの頑健性確認は未計画・未実行。
- 実行中の GPU ジョブ(fmt → mix → tasks)は変更なし。
- 22時台: 中間発表デッキを改訂(42ページ)。本編 8–20 を「問い→データ→手順①②③→結果(戻す/切る/末尾は選択肢を読む/一律補正でない/経路差)→効率化→まとめ」に再構成。旧「回答の例」「ヘッド数曲線」「解釈上の課題」は補足22–24へ。ID 一覧の旧ページ番号は無効。
