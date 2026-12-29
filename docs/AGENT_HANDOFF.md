# AGENT_HANDOFF — Codex / Claude 共有の現在地(必ず最初に読む)

最終更新: 2026-12-18(更新した agent と日時を末尾の「更新履歴」にも追記すること)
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
- **2026-12-10 方針再評価**: 指導教員から「なぜ動画を使う研究か」が不明との指摘。現行の q2l 10ヘッドは遮断なしの回答を復元するが、選択肢文への注意・位置偏りでも説明でき、時間情報の利用は未立証。進行中のデータ増・再選抜は頑健性を測る別目的として維持。新たな中心仮説案は、同じ質問・選択肢でフレーム順だけを反転したときの出力差に、固定ヘッドが寄与するか。設計・限界は `experiments/2026-12-10_video_necessity_reframe.md`。新規実験は未実行。
- 中間発表デッキは並行編集により全40ページ（本編16、区切り1、補足23）、Google Slides revision `EHjyNWPcf1NwhA`（2026-12-09確認）。本編の画面のみの再評価は直前の51枚版（同じ本編見出しと順序）を画像確認し、11枚目の図外の160個主張、12枚目の下部長文、13枚目の結論欠落、14枚目の過密、16枚目の箇条書き過多を指摘。詳細 `experiments/2026-12-09_slide_screen_only_review.md`。40枚版の全画像再監査、発声・実機投影は未実施。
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
- **2026-12-11 以降の中心(利用者指示)**: ヘッドと経路・元論文を土台に、時間が必要な問題の正答率を学習なしで上げられるかを調べる。流れは `experiments/2026-12-11_research_flow_accuracy.md`、段階1の事前固定は `experiments/2026-12-11_stage1_tai_protocol.md`。やってみた結果を先生に相談する(相談1は段階1の後)。TOMATO と未使用の課題は最終評価まで使わない。以下の古い項目より優先する。
0. `experiments/2026-12-10_video_necessity_reframe.md` に沿い、GPU追加前に時間順反転が妥当な動画と独立演技数をCPUで棚卸しする。現行ヘッドを動画固有と呼ばず、陽性対照と新規独立動画の可否を先に確認する。進行中の別目的の再選抜ジョブはこの分析で変更しない。
1. `experiments/2026-12-09_slide_screen_only_review.md` の画面上の欠陥を、ノートで補う前提を置かずに修正する。主結果の回答一致と正答率を画面で区別する。修正後に現行デッキ全ページを描画して確認する。
2. 本編16枚の通し練習と実機投影での可読性確認。既存の15分配分表 `docs/thesis_talk_track_20261207_15min.md` は現行40ページに未追随の可能性があり、発声は未測定。高注意量対照は事後比較として保持し、内容判断と位置偏りを分けたと主張しない。
3. 次の確認実験は現在のTVBench分割には未使用動画がないため保留。新たな演技単位で独立な群と、内容判断と位置の偏りを区別する事前固定設計が得られてから着手する。STは演技ID対応資料を確認する。
4. トークン削除8/8・全反復完了。旧.05全語彙基準は今回も超過、12/4事後改訂の回答/選択肢差基準のみPASSと区別。速度はN8探索、詳細experiments/2026-12-05_token_drop_result.md。今回結果後の基準変更は禁止。
- 追加のヘッド・層探索を再開しない。GPUを使うときは1ジョブのみ。

## 4. 実行中ジョブ / 再開方法
- 段階1 `mtf-stage1-tai` は 2026-12-12 01:45 に完了。実行中ジョブなし。段階2は未着手(事前固定が先)。
- **2026-12-10 Codex 読取のみ**: `handoff_check.sh` で複数のキュー待機スクリプトとGPU使用中のジョブを確認。現行のデータ増・AA再選抜系ジョブはこの方針再評価で停止・変更していない。詳細な再開手順はこの文書末尾の2026-12-10 Claude記録を優先。
- **履歴: 2026-12-05 Claude開始: systemd user `mtf-n8-dec05.service`**（scripts/mtf_v2/queues/queue_n8_reinforce_20261205.sh）。順に ①トークン削除test220本 ②q2l速度dev156本 ③注意量対照test4セル。見込み約2時間。出力 ~/external/mtf_v2/outputs/{token_drop_acc_20261205,attention_control_20261205}/。計画: experiments/2026-12-05_token_drop_accuracy_plan.md、2026-12-05_attention_control_plan.md。途中の効果は読まない。再開は同じキューを再実行（削除と対照は完了分を飛ばす。q2l速度は最初から）。
- **17:48 JST Codex完了**: mtf-attention-dec05.serviceは終了コード0で停止、q2l-AA134/ST86・v2q-AA134/ST86全件。新raw4件/旧参照の検証・parity最大0後に解析。独立監査一致。結果・限界はexperiments/2026-12-05_attention_control_result.md。GPUの後続ジョブは起動していない。
- **履歴: 05:14 JST**: 05:07のWSL再起動で旧mtf-n8-dec05.serviceは消失。q2l計時は95/156件保存＋末尾切断を確認、元ファイル保全。GPUプロセスなし。残61件を新規shardへ再開。05:16 mtf-q2l-resume-dec05.service、MainPID4853。`flow_q2l_timing.py --n 156 --skip 30 --reps 1 --resume-from ~/external/mtf_v2/outputs/token_drop_acc_20261205/q2l_timing_20261205_045439.jsonl --out ~/external/mtf_v2/outputs/token_drop_acc_20261205/q2l_timing_20261205_resume_shard01.jsonl`。注意量対照はその後、検証修復中。
- **履歴: 05:02 JST Codex確認**: mtf-n8-dec05.service active、GPUはq2l速度dev156のみPID1287696。token220は完走・独立監査済み。後続注意量対照は検証修復を準備、結果未閲覧。以下の停止記録は履歴。
- **履歴: 2026-12-05 01:45には実行中ジョブなし**。mtf-resume-dec05.serviceは全キュー正常終了、ExecMainStatus0、inactive/dead、GPU compute process0。
- 順序追試AA134/ST86、token削除8/8、head-count156/156は完走・独立監査・集計公開済み。再推論しない。追加のヘッド・層探索を開始しない。
- 最新確認したSlides revision `EHjyNWPcf1NwhA` は40ページ（本編16、区切り1、補足23）。2026-12-09の画面のみレビューは51枚版の本編を対象とし、並行編集後の40枚版は全画像未再監査。スライド未編集、GPUジョブには触れていない。修正指示は `experiments/2026-12-09_slide_screen_only_review.md`。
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
- 22:55 ごろ: デッキ再改訂(44ページ)。本編19枚: 経路確認と動画トークン削除は補足へ、「なぜ10個か」「10個は何を見ているか」を追加、指標は「元(無遮断)と同じ答えの割合」に統一。なぜ10個かの値は curve_q2l_20261202.jsonl から再計算(上位 10/20/40/80/160 = 96.8/98.7/99.4/97.4/97.4%、無作為2組平均 61.5/62.8/63.1/66.4/72.1%、dev 78本×2順、事後の指標)。利用者が手で編集している可能性あり(編集前に必ず読み直す)。

## 2026-12-08 23:40 (Claude) 形式比較 完了
- `experiments/2026-12-08_format_compare_result.md`: 自由記述では動画→末尾が支配的(上位10の戻り率 0.50/0.24、支持)、質問→末尾・動画→質問は小さい。多肢選択はその逆。30分定期報告は停止。
- 残り: mtf-mix-dec08(30:13 混合)、mtf-tasks-dec08(3課題)。完了後に検証・記録。

## 2026-12-09 (Claude) デッキ修正(利用者指摘)
- 旧11枚目(手順①)は手順②へ統合し、非表示で末尾へ。本編は18枚。
- 14枚目「なぜ10個か」を折れ線に変更(図形で描画、指標は元と同じ答えの割合、dev AA 156本、k=0..10、mtf_head_count_20261205.json の changed から算出: 60..96%)。10〜160個の表は補足24枚目へ。ページ番号とノートの参照を更新。
- 形式比較(自由記述 vs 多肢選択)のスライド追加は利用者の返事待ち。

## 2026-12-09 00:50 (Claude) 30:13 混合実験 完了
- `experiments/2026-12-09_pathway_mix_result.md`: 混合は有効経路より全接続から遠い(−0.513 nat [−0.60,−0.43])。教授の仮説は不支持。正答率 60.3→57.5(差の区間は0を含む)。
- 事後・探索的: 有効経路は B への回答が 185→252/320。正解A 53→30%、正解B 67→86%。次の候補: 選択肢順の入替対照(未実行)。
- 残り: mtf-tasks-dec08(3課題)。

## 2026-12-09 01:00 (Claude) 利用者指示で実験停止
- mtf-tasks-dec08 を停止(systemctl --user stop)。smoke 3課題は完了、test は物体の数え上げ(OC)の途中 9件で中断(`~/external/mtf_v2/outputs/more_tasks_20261208/test_OC.jsonl`、途中の値は未解析)。動作の順序・移動方向の test は未実行。GPU 空き。
- 再開時は新しい出力名で、OC から --done_from などで続きを取るか最初からやり直す。選択肢順入替の対照も未実行(提案のみ)。

## 2026-12-09 (Claude) デッキ全体の再点検と修正
- 本編: 2枚目の表見出し「背景」→「動機」、6枚目の題を「経路ごとに効く層が違う(元論文)」、8枚目「通常の回答」→「元の答え」、9枚目の用途表を簡潔化し場面は動作で選んだ10個を使うと明記、10・11枚目の本文が表に重なる崩れを修正、16枚目の列名と余白、17枚目に「ここまでは多肢選択。自由記述では主な経路が動画→末尾」とフレーム間の行は開発用の結果と明記、18枚目まとめを形式比較の結果に合わせて更新(「2択でしか」「次:回答の形式」を削除)。17・18枚目のノートも更新。
- 補足: 24枚目の表の文字を14ptに、32・39枚目の旧指標の言い回しを修正。

## 2026-12-09 (Claude) デッキ: 太字削減・題の短縮
- 本編の表の行見出し・値の太字を解除(表の見出し行と、まとめの「分かったこと」「残る課題」だけ残す)。題を短縮(効く層は経路で違う/末尾は選択肢を読む/ヘッドの選び方/10個で回答が戻る/10個を切ると崩れる/なぜ10個か/10個の注意の向き先/偏りの補正ではない/集まるのは質問→末尾)。9枚目の本数の表を削除し「選抜・検討・最終評価で別々の動画」の1行に。13・16枚目の本文を簡潔化。

## 2026-12-09 (Claude) デッキ: 元論文の結果を補強、「効く」禁止
- 利用者指示: スライドで「効く」という表現は使わない(ノートも含め置換済み)。
- 新6枚目「フレーム間を切ると」: 元論文 Table 2(前半16層でフレーム間遮断、元は正解の問題が誤答になる割合: 物体の数60.8/移動方向44.8/動作の反対24.1/動作の順序20.2/場面の変化18.0%)と図2(画像のみの LLaVA-NeXT-7B はほぼ影響なし)。arXiv 2510.13251v2 HTML で値を確認(2026-12-09)。Table 2 がどのモデルの値かは本文から未確認。
- 7枚目「経路ごとの層(元論文)」に3段階の流れを記載、8枚目「接続を42%に絞る」に手元の再現値(AA320: 60.6/60.3/49.7%)を追加。9枚目「本研究の問い」は表をやめ、問い1文+3行に。以降のページ番号と相互参照を+1。本編19枚、全45ページ。

## 2026-12-09 (Claude) デッキ全45ページの見やすさ点検
- 13・14枚目の棒の色を他ページと同じ紺と灰に統一。11枚目の注記の「→ 質問→末尾」を普通の文に。12・13・41枚目の注記が表や下線に重なる位置を修正。15枚目は「開発用の動作156本」を本文へ移し、注記を1行に。
- 残る見にくさ(未修正): 補足36・41枚目の図は画像のため文字が小さい。10枚目は表を外したので下半分が空いている。

## 2026-12-09 (Claude) 本編9–19枚の再設計(利用者指摘)
- 9枚目: 元論文→本研究の2枚カード+矢印。質問→末尾の候補320個(32×10)の格子に、選んだ10個(L16h5, L17h3/30, L18h13, L19h9/10/30, L20h4, L21h10/28; 0始まり)を紺で表示(位置は隠し45枚目の格子から転記)。
- 10枚目: 課題2枚のカードと「ヘッドを選ぶ→方法を決める→最終評価」の流れ。12枚目: 表をやめ①選ぶ/②確かめる+4状態のカード。
- 15枚目: 折れ線を「元と違う答えになる割合」に変更(40→23→4%、5%の破線)。値は開発AA156本 62,62,52,54,51,36,36,25,23,13,6 本。
- 16枚目: 表を廃止、「質問→末尾の10個」と経路を明記、選択肢の文への注意 62〜78%(4個) vs 同層他ヘッド 4〜8%。17枚目タイトル「動画ごとに答えを戻す」。19枚目: 結論1行のバナー+分かったこと3点・残る課題2点(元論文どおりの部分は削除)。
- 注意: 既存要素の updatePageElementTransform は size 3000000EMU×scale で保存されているので、scale を保ったまま EMU で指定すること(scale=1 にすると巨大化/縮小)。
- 追記: 上の再設計は利用者が「微妙」と判断し不採用。利用者が版の履歴で直前の版に戻す。次の方針は「情報の経路の図(4枚目)を軸に、10個のヘッドが質問→末尾のどこにあるかを示す構成」。

## 2026-12-09 (Claude) 経路図を軸にした再設計: 試作2枚
- 利用者が版の履歴で再設計前の版に復元(確認: rev LaU1yUpt9IfcUQ、45ページ、再設計要素なし)。
- 9枚目: 4枚目と同じ経路をネイティブ図で横一列(動画1..8 → 質問・選択肢 → 末尾)に描き、質問→末尾の矢印だけ紺。点線で格子(32×10=320個、灰)に拡大。「この矢印の中身」。
- 12枚目: 表を廃止し、同じ図の一部(質問・選択肢→末尾)で3状態(全部切る=破線✕、選んだ10個だけ戻す=紺、無作為10個=灰)。本文2行(選ぶ/比べる)と測るもの。
- 13–19枚目は未着手(利用者の方向確認待ち)。
- 9枚目: 利用者指摘で320個の格子を廃止。点線の拡大先を1つの枠「この矢印の中にヘッドが320個 / 32ヘッド×10層(16〜25層)」に変更。
- 9枚目(再): 利用者選択で「検証できる仮説」型に変更。経路図と枠を削除。「仮説：答えは少数のヘッドに集まっている」＋支持条件3つ(戻すと戻る/切ると経路全体と同じだけ崩れる/無作為の同数では起きない)＋注(質問→末尾320個、少数＝10個は評価前に固定)。13・14枚目の結果(63→95%、60%=60%、無作為63%・99.6%)と対応。
- 9枚目(文言): 「答えを運ぶのは、ごく一部のヘッドではないか」「もしそうなら、次のことが起きるはず」＋3項目を自然な表現に。灰色の文字を通常の濃色に。
- 9枚目: 「もしそうなら…」→「確かめること」。10個の言及を削除(15枚目「なぜ10個か」の意味を保つため)、注は「調べる範囲：質問→末尾の320個」。
- 12枚目: 「することの中身」表を廃止し、質問・選択肢→末尾の3状態図(全部切る/上位だけ戻す/無作為に同数)＋「選ぶ」「比べる」2行＋測るもの。
- 15枚目: 重なっていた折れ線を作り直し。「元と違う答えになる割合」(開発AA156本: 40→23%(5個)→4%(10個))と5%の破線。本文「経路を全部切ってから…1個ずつ戻していく」、脚注「10個で4%と、5%を下回る。160個まで…ほとんど変わらない(補足25枚目)」。ノート更新。
- 16枚目: 「質問→末尾の10個」と経路を明記、開発本数と「分散」を削除(表: 4個 62〜78% vs 同層の他ヘッド 4〜8%、残り1個は問題文に80%)。ノートの「分散」も置換。
- 17枚目タイトル「動画ごとに答えを戻している」。19枚目: 元論文の再確認にあたる結論を削り、分かったこと3点・残る課題2点に。
- PDF出力で全45枚を描画し確認: 12/15/16/17/19に重なり・はみ出しなし。10枚目の見た目改善は未着手(カード型は不採用なので別案を要提示)。

## 2026-12-09 (Claude) 追加3課題の実験を再開
- 利用者指示「実験再開して」。`scripts/mtf_v2/queues/queue_more_tasks_resume_20261209.sh` を systemd user `mtf-tasks-resume-dec09` で起動(ログ `~/external/mtf_v2/outputs/more_tasks_20261208/queue_resume_20261209.log`)。
- 順: OC 残り(--done_from 旧 test_OC.jsonl 9本 → 新 shard `test_OC_resume_20261209.jsonl`)→ MD 全108 → AS 全164 → 解析(OC は2 shard をカンマ連結、loader が重複拒否・cohort 完全性を確認)。解析器はカンマ連結のハッシュ記録に対応するよう1行修正。プロトコル・閾値は不変(2026-12-08_more_tasks_protocol.md)。途中の値は見ない。
- 中断時: 各 shard を --done_from に足して新しい出力名で再開。

## 2026-12-09 (Claude) スライドのグラフを Matplotlib 化(利用者指摘「グラフを直接作るのは誠実でない」)
- 図形で手描きしていたグラフを、保存済みの結果ファイルから Matplotlib で描いた画像に置換: 10(動画の使い分け、split ファイルから)、13(test 復元、heldout 生出力から再計算)、14(dev 遮断、hc_knock 生出力から)、15(head_count 要約)、16(注意の向き先、hc_attn 生出力から)、17(offset_control 要約)。スクリプト `scripts/mtf_v2/build_dec09_{slide_figures,split_figure,restore_block_figures}.py`、図と manifest(入力 sha256)は `results/figures/slide_figures_20261209/`。画像は raw.githubusercontent の commit 固定 URL で挿入。
- 再計算で判明: 13枚目の動作「無作為10個を戻す」は 63.5% で、四捨五入すると 64%(旧表は 63%)。図は 64%。他の値は一致(60.3/60.3/99.6、63/95、69/69/88)。
- 利用者指摘で 10・16枚目の橙をやめ紺の濃淡に、10枚目は本数を表示しない。17枚目の注は1行に(選択肢入替の記述を削除)。6枚目(元論文の値)は図形のまま。
- 追記: 10枚目の使い分けの帯グラフは利用者指摘(幅の意味が読めず不信感)で削除。results の split*.png は未使用。代わりに利用者選択で「場面の問題例」(開発用 Top099_04845: 通りから縁日へ(正解)/縁日から通りへ、英語の質問と選択肢を和訳)を3枚目と同じ書き方で追加。場面の動画は市販映画の一場面で俳優の顔が写るため、画像は載せない。

## 2026-12-09 14:05 (Claude) 追加3課題 2回目の再開
- 07:00頃のマシン再起動で mtf-tasks-resume-dec09 が MD 106/108 で停止(記録は全行正常)。OC は 9+78=87/87 で完了済み。
- 利用者指示「再開して」で `scripts/mtf_v2/queues/queue_more_tasks_resume2_20261209.sh` を systemd user `mtf-tasks-resume2-dec09` で起動(ログ `queue_resume2_20261209.log`)。MD 残り2本 → `test_MD_resume_20261209.jsonl`(14:04完了)、AS 全164 → `test_AS.jsonl`(14:04開始、約50秒/本、16:30頃完了見込み)→ 解析(MD・OC は2 shard をカンマ連結)。プロトコル不変、途中の値は見ない。
- 再起動で止まった場合: AS を --done_from test_AS.jsonl と新しい出力名で続け、解析の AS もカンマ連結にする。

- 2026-12-09 16:22 Claude: 追加3課題の実行・解析完了(AS164/MD108/OC87、重複なし、独立再計算一致)。q2l は3課題すべて支持(対比 +0.66〜+0.86 nat、Holm p<1e-20)。v2q は AS・OC 支持、MD は不支持かつ ±0.133 と同等(TOST p=0.005)。結果 `experiments/2026-12-09_more_tasks_result.md`、要約 `results/mtf_more_tasks_20261209.json`。GPU 空き。次: 図化。

- 2026-12-09 Claude: 追加3課題の動画ごとの変化の分布図 `results/figures/more_tasks_dist_20261209/more_tasks_dist.png`(生成 `scripts/mtf_v2/build_dec09_more_tasks_dist_figure.py`、入力 sha256 は manifest)。縦軸はモデル自身の通常時の答えの対数確率の変化の絶対値。

- 2026-12-09 Claude: スライド修正(利用者指摘「11が浮いている・17の言いたいことが不明」)。旧11「末尾は選択肢を読む」を「質問→末尾を調べる理由」に改題して「本研究の問い」の直後(新10)へ移動、評価データは新11。17は問いを「10個が一定の偏りを足すだけなら、全動画に同じ量を足せば同じ結果になる」、結論を「最適な量でも10個に届かない。一定の偏りでは説明できない(事後の解析)」に書き換え。3枚をサムネイルで確認済み(全スライドの再描画監査は未実施)。

- 2026-12-09 Claude: スライド14「10個を切ると崩れる」を削除(利用者承認。冗長・別指標「約7割」が唐突)。本編は18枚、補足は20〜44枚に再採番(全44枚で自番号一致をPDFから確認)。入替: 旧17「動画ごとに答えを戻している」を注意の向き先の前(新15)へ(まとめの順に合わせる)。9枚目: 確かめることを2項目に、範囲を「16〜25層、各層32ヘッド=320個」に明記(経路=層範囲×ヘッドの定義)。参照: 14枚目「補足24枚目」、補足32「本編14枚目」。「切る」結果は補足30(10ヘッドの遮断)に残る。未対応: まとめ18の「残る課題」(他の課題でも同じ10個で戻るか)は、追加3課題の結果(experiments/2026-12-09_more_tasks_result.md)で一部済み。結果スライド未作成。スピーカーノートは後回し(利用者指示)。

- 2026-12-09 Claude: スライド大改訂(利用者指示: 15枚目が分かりにくい→点検・研究の主張整理・照合を先に実施)。(1)新14「別の課題でも戻る」(AS/MD/OC test、質問→末尾、元と同じ答えの割合 94/69/83% 対 全遮断55/21/41
- 2026-12-09 Claude: スライド大改訂(利用者指示: 15枚目が分かりにくい→点検・研究の主張整理・照合を先に実施)。(1)新14「別の課題でも戻る」(AS/MD/OC test、質問→末尾、元と同じ答えの割合 94/69/83% 対 全遮断55/21/41%・無作為55/21/41%、図 results/figures/more_tasks_agree_20261209)。(2)15「なぜ10個か」→「戻す数を増やすと」: 10は事前固定で曲線は事後記述(2026-12-05 log)なのに5%基準のように見えていたため、5%破線とオレンジを削除し図を再生成(results/figures/headcount_20261209、script build_dec09_headcount_figure.py)。(3)16「動画ごとに答えを戻している」→「10個は一律の偏りではない」、問いを「10個を戻す代わりに全動画で1番目の選択肢の点を同じだけ上げる」に。(4)12に「上位10個を使う」。(5)19まとめに他3課題を追加、残る課題から他課題を削除。(6)補足46・47に動画ごとの分布(質問→末尾/動画→質問、results/figures/more_tasks_dist_rows_20261209)。再採番: 本編19枚、補足21〜47(PDFで全ページの番号一致を確認)。未解決の指摘: 18の「自由記述では主経路が動画→末尾」は本編に根拠スライドなし(補足44は24本)、8の「有効経路(42%)」が未定義、11が「2択」だが移動方向は4択、17の注意図に結論文がない。スピーカーノートは後回し。

### 2026-12-09 (slides) deck cleanup: jargon removal, free-form appendix, font sizing
- Deck 1NO7BP04r2Mnm8BAo8PkUkTXfjk7CK9IWzJ9XR7usoMk is now 50 slides (main 1-19, appendix 20-50).
- Removed jargon/chronology wording (開発用/事前/事後/固定テスト/選抜): PDF text scan finds 0 hits (speaker notes not scanned; notes postponed by user request).
- Added appendix 48-50 (free-form method, path role by answer format, v2l 10-head restore), figures from results/mtf_format_compare_20261208.json via scripts/mtf_v2/build_dec09_freeform_figures.py.
- Font sizes standardized (lead 18pt, foot 16pt); figures regenerated with larger fonts; slides 46/47 image shrunk to avoid overlap; slide 18 text2 shortened.
- Open: slide 8 "有効経路(42%)" undefined; slide 11 says 2択 but Moving Direction is 4-choice; slide 17 has no conclusion sentence; speaker notes still contain old wording.
- No new experiments; GPU idle.

- 2026-12-09 Codex: 現行Google Slides revision `wQHBaCxncBbHtA`（全50・本編19）を画像・本文で厳格レビュー。内容・視覚の独立監査も実施。結果初出13枚目、正答率との区別、必要性62/156の本編欠落、追加3課題と自由記述の導入不足、14・17枚目の小さい図、ノートの旧記述を指摘。評価のみ、スライド編集・新規推論なし。詳細 `experiments/2026-12-09_slide_strict_review.md`。

### 2026-12-09 (slides + run) 先行研究の流れ、42%、16枚目、保護付き混合の実験
- Slides: 先行研究の順を「経路→遮断手法→経路ごとの層(6枚目)→フレーム間を切ると(7枚目)→有効経路(8枚目)」に入れ替え。8枚目に有効経路=各経路の有効な層だけを残した接続(全体の42%)と無作為=同割合、を明記。16枚目を「全部切ると2番目に偏る→一律補正で同じ結果になるか」に書き直し。11枚目は「2択(動作・場面)」。
- MD の選択肢数: 利用者は2択と認識。生データ(test_MD.jsonl)の正解記号に C があり、正答26/108≈偶然水準25% → 4択(実験ログ 2026-12-08_more_tasks_protocol も4択)。要確認。
- 実験(進行中): 有効経路30+無作為13の混合で、q2l上位10ヘッドの末尾→質問欄を必ず残す(段階1)。非劣性基準を満たせば無作為23(share 20/43)の段階2へ。プロトコル experiments/2026-12-09_pathway_mix_protected_protocol.md(実行前にコミット済み)、キュー scripts/mtf_v2/queues/queue_pathway_mix_protected_20261209.sh、systemd user unit mtf-mixp-dec09、ログ ~/external/mtf_v2/logs/mixp_20261209.log、出力 ~/external/mtf_v2/outputs/pathway_mix_protected_20261209/。スモーク 8/8 とパリティ 8/8 一致。結果は未確認。

### 2026-12-09 (slides) 厳格レビュー experiments/2026-12-09_slide_strict_review.md への対応
- 利用者確認: Moving Direction は4択(2択は動作・場面のみ)。11枚目は2択表記を動作・場面の説明文に移し、14枚目に「移動方向は4択」。
- 対応: 11枚目に独立性の注記(動作は76/134本が同じ演技の別映像) / 13枚目に「元=遮断なしの答え、正解とは限らない、正答数 通常82/134→10個79/134」 / 17枚目に結論文(選択肢の文への注意が大きい、役割までは示さない) / 10枚目の断定を「とみられる」に緩和 / 5枚目の題を短縮。
- 未対応(判断): レビュー2(62/62/0.7本の本編化)・4(自由記述の根拠提示)・5(2枚目の予告)・7(ノート更新、利用者指示で後回し)。
- 2026-12-09 利用者判断: レビュー対応で入れた修正(13・17枚目の注記、11枚目の注記、14枚目の4択表記、10枚目の緩和、5枚目の題短縮)は冗長として全て元に戻した(13枚目の本文18ptのみ残存)。実験の定期報告(30分ごと)を設定。

### 2026-12-09 (slides) 利用者指摘への対応(先行研究表記・順序・13/14/16/19・MD考察)
- 「元論文」→「先行研究」に全置換。先行研究スライド(4〜8)の題頭に「先行研究：」、9枚目から本研究。4・5枚目を入れ替え(手法→経路)。8枚目は先行研究の報告値(51.5/51.2/40.1)と再現(TVBench 5タスク1322問: 53.3/51.4/43.0、保存済み出力から再計算)の比較図(scripts/mtf_v2/build_dec09_repro_figure.py)。9枚目の余白を再配置。10枚目の題を「選択肢の文は末尾へ運ばれるか」に変更。
- 13枚目に14枚目の条件文を移し、14枚目は図を大きく(注記削除)。16枚目は「一律の補正」の定義を明記。19枚目を数値入りに改訂、残る課題に「移動方向で戻りが弱い理由」。
- 補足に新48枚目「移動方向で戻りが弱い理由」(scripts/mtf_v2/build_dec09_md_confidence_figure.py、記述的・事後の分割)。補足の番号は49〜51に繰り下げ。
- MD の観察(more_tasks test): 全遮断の答えは MD で D 101/108(2択は B 163/164)。通常時の1位2位差(gap12)の中央値は MD 0.46 / OC 0.42 / AS 1.63 nat。差<0.3 の動画は MD 37/108。回復率は差が大きいほど高く(差≥1で3課題とも100%)、MD は差が小さい動画が多い。原因は未検証(仮説: 選んだ10個は2択のAAで選ばれた/正答率が偶然水準で通常の答えが不安定)。
- 注意: 新48枚目のスピーカーノートは複製元(動画→質問)のまま。ノートは後回し指示。
- 2026-12-09 19:26 保護付き混合(段階1)完了: 主解析 −0.436 nat [−0.522, −0.351]、非劣性基準を満たさず段階2は不実行(事前規則)。保護の効果は +0.077 nat のみ。詳細 experiments/2026-12-09_pathway_mix_protected_result.md。
- 2026-12-09 正解のみ/全動画の確認(CPU、q2l 動作 test 134本、~/external/mtf_v2/outputs/heldout_20261203/q2l_AA*.jsonl、m=正解−最良の誤答のロジット差): 通常で正解82本のみ=元と同じ答え 全部切る66%/無作為10 66%/10個94%、通常で誤答52本=60%/60%/96%、全動画=63%/64%/95%。正解率は通常61%→10個を戻して59%(上がらない)。先行研究の公式コードは既定で正解サンプルのみ(--sample_mode correct)。本研究の主結果は全動画(ラベル不要設計)。13枚目の対象が全動画であることをスライドに明記するか未決。

## 2026-12-09 slide 16 move and Table 3 provenance (Claude)
- Slide "10個は一律の偏りではない" moved to appendix (now slide 51); main = 1-18, appendix = 19-51; slide-18 bullet replaced; numbering verified in PDF (0 errors).
- Prior-work Table 3 (ar5iv v1): 42% = attention edges retained (10.8M/25.7M); 51.5/51.2/40.1 are the paper's TVBench values. "52.5" does not appear in the paper. NOT verified: whether the TVBench column is the full benchmark or the 5 tasks. Our repro (n=1322, 5 tasks): 53.3/51.4/43.0. "5タスク平均" removed from the paper side of slide 8.
- Open: correct-only wording on slide 13; slide-51 legend; path-type mix decomposition (needs new pre-registration).

## 2026-12-09 Table 3 (51.2) method check from released code (Claude)
- Source: ~/external/map-the-flow/analysis/effective_pathway_analysis.py + scripts/analysis/*7b*.sh (read, not run).
- Metric: first-token argmax at last position after "Best option:(" vs gold letter, over ALL questions of the selected task (no correct-only filter in this script). Per-task accuracy; --task_id -1 (default) = every task in the TVBench dataset class (10 tasks), 0/3/5/6/8 = our 5 tasks.
- Effective: inter-frame L6-15, video->question L6-20, question->last L16-25 (0-idx 5-14/5-19/15-24); video->last, last->last all layers off; video->video blocked after L20, question->question after L25.
- Random (--random_block_ratio 0.58): per layer, independent random edges drawn only from lower-triangular edges with row,col >= video start (system-prompt edges not blocked); count = 0.58 x ntoks(ntoks+1)/2.
- Paper text for Table 3 does not state which tasks/N. Shipped script default suggests the full 10-task TVBench; our local tvbench_root has only the 5 tasks (1322 q), so our 53.3/51.4/43.0 is NOT the same set as 51.5/51.2/40.1. Unverified: exact paper eval set.

## 2026-12-09 slide 10 and figure style (Claude)
- Slide 10 now shows "share choosing the hidden option, before -> after" instead of the 2nd-option share: AA opt1 42->23, opt2 58->37; ST opt1 25->14, opt2 75->59. Derived as 1 - (2nd-option share) from experiments/2026-11-18_new_research_plan_map_the_flow.md l.539 (AA 0.58/0.77/0.37, ST 0.75/0.86/0.59); assumes the A/B choice shares sum to 1 (2-way readout). "なし" and "質問欄すべて" rows dropped from the slide.
- Figures for slides 8, 16, 47, 51 rebuilt with thinner bars and larger legends above the plot (commit 1ce42f6, results/figures/{repro_20261209d,slide_figures_20261209b,md_conf_20261209c}); images swapped in place at same size/position (new IDs *_b).

## 2026-12-09 slide 6 wording, slides 13/14 figure alignment (Claude)
- Slide 6: prior-work layer ranges (6-15 / 6-20 / 16-25) were chosen from Action Antonym knockout only (paper App. H: 5-layer intervals with mean prob drop < -5%), then the same ranges are used for every task/benchmark (code: fixed ranges in effective_pathway_analysis.py). Slide text now says so.
- Slides 13/14 figures rebuilt with identical figure height (3.9 in), type size and placement scale (680k EMU/in), commit d4d29e1; images replaced in place (img13_restore_b, mt_img2_b).

## 2026-12-09 20:10 pooled-head selection run started (Claude)
- User request: find heads that also restore Moving Direction, generalize across tasks (later other datasets). Protocol committed first: experiments/2026-12-09_pooled_heads_protocol.md (selection = mean per-task z of LOO scores over AA(existing)+AS+MD+OC dev, top-10 = P10; test eval on AA/ST/AS/MD/OC test with restore_P10 only new; primary = MD P10 vs AA10 McNemar, delta 5 pp).
- Running: systemd user unit mtf-pooled-dec09b -> scripts/mtf_v2/queues/queue_pooled_heads_20261209.sh (smoke passed; MD -> OC -> AS LOO, 30 dev videos x 320 heads each, ~3.8 h per task, ~11.5 h total). Outputs ~/external/mtf_v2/outputs/pooled_heads_20261209/, logs ~/external/mtf_v2/logs/pooled_*. Hourly cron report (session-only).
- TODO after LOO: write select_pooled.py (z-normalize, pooled top-10, split-half/overlap diagnostics), flow runner for restore_P10 on test (derive from flow_format_compare_tasks.py, parity check normal/full), analysis. No test run before P10 is frozen.

## 2026-12-09 slide 16 figure redesign (Claude)
- Slide 16 chart rebuilt (commit e846bae, results/figures/slide_figures_20261209d/attn.png): rows labelled ヘッド1-10 (sorted by option share), blank row before the same-layer average, stem % printed only when >=10% (only head 10: 80%), legend above. Image id img16_attn3 (scale 134.47 on 52800x25300 base). Note: the API stores image size as 52800 wide; set width through scaleX, not size.
- LOO queue speed check: MD ~24 lines/min at start (AA run was ~42/min); re-measure at hourly report.

## 2026-12-09 deck reorder (Claude, user-approved)
- Old slides 7 (paper_t2_slide, frame-to-frame cut) and 10 (r_read_slide, hide-option-text table) moved to the appendix right after the divider (now 18, 19). Old 15 (headcount curve "残すヘッドを増やす") moved forward to follow "ヘッドの選び方" (now 11).
- Main = 1-16, divider 17, appendix 18-51 (old appendix pages 20-51 unchanged). Page numbers updated, appendix text "本編15枚目"→"本編11枚目". PDF check: 51 pages, 0 numbering errors.

## 2026-12-09 free-form removed from main; frame-to-frame row removed (Claude)
- Main slide 16 (まとめ): bullet "自由記述では…" removed. Main slide 15: sentence "ここまでは多肢選択。自由記述では…(補足48〜50枚目)" removed; table row フレーム間 (dev-only 156/69, "確認できるヘッドなし") removed; title "集まるのは質問→末尾" -> "経路で戻り方が違う". Free-form slides stay in the appendix (48-50).
- Caveat recorded: per-path heads were selected inside each path's own layers (q2l 15-24, v2q 7-12 for top-10, ff separately), so a "no effect" for ff is not simply a layer-overlap artifact; the table nevertheless compared paths with different layer ranges and pool sizes (480/320/320), so a "concentrates in q2l" claim is not supported by that table alone.

- 2026-12-09 Codex: revision `DOEWZF-psWMOAg`（本編16・全51）の全ページを発表者ノート抜きで画像評価。`IjLd_3e_8Mdodw` で11枚目を再確認。その後、並行編集で `EHjyNWPcf1NwhA`（本編16・全40）となった。大学テンプレートは自然だが、11の図外の160個主張、12の下罫線付近の長文、13の余白と結論欠落、14の過密、16の箇条書き過多を指摘。削除済み補足44–46は現行修正対象外。スライド・GPUジョブは変更していない。詳細 `experiments/2026-12-09_slide_screen_only_review.md`。

## 2026-12-09 deck cleanup after review (Claude)
- No appendix pointers in the main deck (slide 12 now explains the 2nd-option answer inline; slide 8 gives the reason for q2l inline). Slide 11 figure now shows agreement (60% -> 96%, commit 391bc30; the 160-head claim removed). Slide 14: lead says heads sorted by option-text attention. Slide 16 (まとめ) rewritten: findings incl. "9 of 10 heads attend option text more than stem"; open items = correctness question, per-path union experiment, MD heads + other datasets.
- Appendix triage: 11 slides removed (token-drop x3, logit-based restoration metric x3, frame-to-frame detail, prior-work layer range duplicate, v2q breakdown, timing, direct path); list and reasons in docs/deck_appendix_removed_20261209.md (recoverable from Slides version history). Deck is now 40 slides: main 1-16, divider 17, appendix 18-40; numbers re-set; PDF check 40 pages, 0 numbering errors.
- Slide 14 fact check: the stem-attending head (L16H3, option 4% / stem 80%) is LOO rank 8, not rank 10; adding it moves agreement 84.0 -> 85.3% (23 vs 25 changed of 156). Rank 9->10 (halving 13->6 changed) is L16H30, which attends options (62%).

## 2026-12-10 00:3x pooled-head LOO stopped by user (Claude)
- User asked to stop the experiment and clear the memory cache. Stopped systemd units mtf-pooled-dec09b (LOO queue) and mtf-pooled-test-dec09 (stage-B wait queue); GPU free (386 MiB). Hourly cron deleted.
- State: Moving Direction LOO partial (9069 of 9600 data lines + meta, ~28/30 videos; incomplete, no selection computed); Object Count and Action Sequence LOO not started; no test run; P10 not frozen. Partial file kept: ~/external/mtf_v2/outputs/pooled_heads_20261209/loo_MD_q2l_20261209.jsonl.
- Resume: flow_loo.py supports --done_from (skips completed (path,task,video,layer,head)); resume MD with a new --out and --done_from the partial file, then OC, AS (edit queue_pooled_heads_20261209.sh accordingly; select_pooled.py must then be given both MD files concatenated — it asserts 30 videos x 320 heads). Then restart queue_pooled_test_20261209.sh.
- Page cache: ran drop_cache_user.py (posix_fadvise); buff/cache 13.1 GB -> 3.1 GB. No root, so a full drop_caches was not possible.

## 2026-12-10 slide 10 wording; balanced-N plan (Claude)
- Slide 10 (ヘッドの選び方): "測るもの" removed; top line is one line ("選び方：別の動画で1個ずつ戻し、元の答えに近づく順に上位10個を選ぶ"); bottom line "比べる：選ぶのに使っていない動画で、各状態の元と同じ答えの割合".
- Data-count imbalance across tasks (134/86, 164/108/87, 156, 30 per task for selection) recorded with a plan: experiments/2026-12-10_balanced_n_plan.md (CPU re-analysis with equal-N subsampling first; GPU additions only after a protocol). Not run.

## 2026-12-10 まとめ(slide 16)に今後の展望を追加
- 「残る課題」4項目目: 「学習中に支配的な経路を抑え、容量を使い切れるか確かめる」。根拠は元論文 (arXiv 2510.13251v2) の Future applications (pathway regularization)。論文に学習実験はなく、こちらの計画 experiments/2026-12-08_pathway_regularization_training_plan.md も未実行。
- 速度向上・効率は未測定。主張は「10ヘッドで元の答えが戻る」まで。
- 全体再レンダリングは未実施(slide 16のみサムネイルで確認、はみ出しなし)。

## 2026-12-10 (Claude) 実験再開 + 追加コホート案
- 利用者指示「実験を再開」。`queue_pooled_heads_resume_20261210.sh` を systemd user `mtf-pooled-dec10` で起動(MD は --done_from で残りのみ → OC → AS、ログ ~/external/mtf_v2/logs/pooled_queue_20261210.log)。プロトコル不変。MD は2つの出力ファイルを連結して select_pooled.py に渡す。
- 追加コホート案: experiments/2026-12-10_extra_cohort_protocol.md(未実行)。

## 2026-12-10 (Claude) slide 16 の残る課題を書き換え
- 利用者指示: 課題名が分かりにくい、展望が弱い、容量の話は「学習時に有効経路以外を使って学習し、容量を効率よく使う」に。
- 4項目: 判断に使われているか未確認 / 経路ごとに必要なヘッドを求め合算して全経路で確認 / 戻りにくい問題ではヘッドを選び直し他のデータにも広げる / 学習時に有効経路以外を使って学習し容量を効率よく使う(元論文の提案、学習実験は未実行)。
- 利用者が同時編集中で、3項目目の末尾に誤入力らしい1文字(「お」)が出ている。こちらでは消していない。

## 2026-12-10 (Claude) slide 16 今後の展望
- 見出しは利用者が「今後の展望」に変更済み。項目: データ数を増やし他の問題でも有効経路として使えるか確認 / 戻りにくい問題でヘッド選び直し・他データへ / 経路ごとのヘッドを合算して全経路で確認 / 学習時に有効経路以外で学習し容量を効率よく使う(論文提案、未実行)。
- 「判断に使われているか未確認」の項目は利用者側で削除済みのため戻していない。

## 2026-12-10 (Claude) 訂正: slide 16 で利用者が削除した2項目を誤って戻した → 削除済み
- 利用者が意図的に消した「戻りにくい問題では…選び直し」「経路ごとに…合算」を私が再挿入していたため、再度削除。現在の「今後の展望」は2項目(データ数を増やして他の問題で確認 / 学習時に有効経路以外で学習し容量を効率よく使う)。利用者が消した内容は、指示なしに戻さない。

## 2026-12-10 (Claude) slide 8(本研究の問い)のレイアウト修正
- 「問い」ラベル・本文(q9_main)・確かめること・一覧の左端を x=889000 EMU にそろえ、本文を中央揃え→左揃えに変更。文言は不変。

## 2026-12-10 (Claude) デッキ大幅修正(採点指摘への対応)
- 図: 全遮断／有効ヘッド10個／ランダム10個の順、偶然水準の破線(2択50%・4択25%、ラベルは破線の上)、課題名は TVBench 英語名(Action Antonym 等)。スクリプト build_dec09_restore_block_figures.py / build_dec09_more_tasks_agree_figure.py(最新図 restore_20261210e, more_tasks_agree_20261210e, commit 032dced)。
- スライド: 順序入れ替え(情報の経路→Attention Knockout)、新規 slide 6「遮断する層の範囲」(9層窓、図 window_20261210a、データなし模式図)、評価データ(slide 10)を5課題の表に作り替え(選択肢数・テスト動画数、ヘッドはAction Antonymで選び5課題で評価)、slide 11 の比較に「正解との比較ではない」を明記(指標は元の答えとの一致であり正答率ではない)。本編17枚+補足、ページ番号を実位置に振り直し(補足は19〜40、旧版は32以降がずれていた)。
- 用語統一: 課題(task)/問い(question)、遮断／全遮断、有効ヘッド、ランダム、元の答え。補足スライドの画像内ラベルは旧表記(動作・場面・全部切る等)のまま(未統一)。
- 利用者判断: 11・12・15枚目(旧番号)の「なぜ」は推測の域でありスライドに説明を書かない。14枚目(旧番号)の10個目の質問文ヘッドは「5%基準を満たすために必要で、9個でも本質は足りるが他も見る必要→10個で足りているか未確認」という見立て(推測。今後の展望候補)。
- 未実施: 11枚目の曲線(開発156本)と12枚目(テスト134本)の数字差の解消(テストでの個数曲線のGPU実行が必要)、追加コホート(experiments/2026-12-10_extra_cohort_protocol.md)、複数課題ヘッド選抜LOO(systemd mtf-pooled-dec10 実行中: MD完了、OC→AS)。

## 2026-12-10 (Claude) slide 16 を5課題に拡張 / まとめ書き換え
- slide 16 の表に全5課題×2経路(全遮断→有効ヘッド10個, 元の答えとの一致率, テスト)。新規算出(more_tasks_20261208/test_{AS,MD,OC}*.jsonl, cells.v2q.full / restore_top10, 3 shard連結・重複なし): AS 164 q2l 55→94, v2q 53→72; MD 108 q2l 21→69, v2q 51→46(ランダム10個は49, 戻らない); OC 87 q2l 41→83, v2q 31→62。AA/ST の v2q(70→81, 74→83)は従来の表の値。
- まとめ(slide 17)は数字の羅列をやめ、3項目に: 元の答えを戻すヘッドを320個から10個に絞れた / 同じ10個が別の3課題でも戻す / 10個の多くは選択肢の文に注意を向ける。主張は「戻す」までで正答率・説明の忠実性ではない。

## 2026-12-10 03:04 (Claude) 再起動後の実験再開
- 03:02 の再起動で mtf-pooled-dec10 が停止(MD LOO は完了 9069+533 行、OC は 1655 行まで、AS 未着手)。
- 利用者指示「データ数を増やすのはasap」→ 追加コホートを先に実行: systemd user `mtf-extra-dec10`(queue_extra_cohort_20261210.sh): スモーク→AS dev31+ (142)→MD (94)→OC (30)、完了後に LOO を再開(OC --done_from、AS)。出力 ~/external/mtf_v2/outputs/extra_cohort_20261210/、ログ ~/external/mtf_v2/logs/extra_cohort_20261210.log。プロトコル: experiments/2026-12-10_extra_cohort_protocol.md。中間値は見ない。
- 再起動で止まった場合: dev31_*.jsonl を --done_from に足して新しい出力名で続ける。LOO は OC の loo_OC_q2l_resume_20261210.jsonl も --done_from に足す。
- 利用者判断: 12枚目と13枚目の数字差は「データ数増やしで解消する」。14枚目の Moving Direction 全遮断21%(偶然25%)は偶然からの下振れとして説明不要。

## 2026-12-10 deck revision: review fix list applied (Claude)
- 利用者承認の修正を適用: 図の文字を配置サイズで16pt以上に作り直し(window/layers/repro/headcount/restore/more_tasks/attn、commit aa64ac6, ac7336f。`build_dec10_layers_figure.py` を追加、他は既存スクリプトを更新)。値は不変(再計算で一致確認)。
- スライド: 11枚目の冒頭に 全遮断/戻す/有効ヘッド の定義、✕を5枚目と同じ赤に。8枚目に有効経路の定義と「先行研究の正答率」凡例、ランダム表記。13枚目題「10個で元の答えが戻る」、14枚目題「別の課題でも戻る」(Moving Directionは69%で他より低いと明記、全3課題で戻るとは書かない)。12枚目題「戻すヘッドを増やす」。15枚目は観察のみ(解釈は削除)。17枚目: 1項目目を一文化、限界1行を追加。2枚目に動機/ねらい更新、例スライドを2枚目へ移動(2↔3のページ番号のみ変更)。4枚目にヘッド定義、9枚目に貢献1行。表(2,10,16枚目)を16pt。
- 6/7枚目は統合せず(手法と結果で分ける)。96%(12枚目, dev156)と95%(13枚目, test134)の差はデータ増で解消予定(extra cohort 実行中: mtf-extra-dec10)。
- 未対応: 付録の画像に旧ラベル(動作/場面/全部切る)が残る。

## 2026-12-10 追加データ反映・付録整理・本数そろえ(Claude)
- 追加コホート(dev 31本目以降、選抜に未使用)完了: AS 142 / MD 94 / OC 30。q2l(全遮断→有効10個): AS 60→96, MD 18→81, OC 37→97。v2q: AS 63→73, MD 59→56(戻らない), OC 37→67。出力 `~/external/mtf_v2/outputs/extra_cohort_20261210/dev31_*.jsonl`、図 `results/figures/extra_cohort_20261210a`(Wilson区間は manifest)。
- 利用者指示「前の実験データに合算して表示」: test+追加を合算(AS 306, MD 202, OC 117)して13〜15枚目と表に反映(`build_dec10_pooled_figure.py`, `results/figures/pooled_20261210a`)。注意: 追加コホートのプロトコルは「test と合算しない」だったが、利用者指示で事後に合算。内訳は付録(追加データのみ q2l / v2q)に残した。AA10 は AA dev だけで選んだので、どちらのデータも選抜に未使用。
- 利用者指示「本数のばらつきをそろえる」: 全課題 N=117(OC の全数)に固定乱数(seed 20261210)で揃える `build_dec10_balanced_figure.py`(スモークは ST 除外で成功)。AA はプールが134本(未使用の動画なし、dev186はAA10の選抜に使用)、ST は dev 31本目以降 69本を追加実行中(systemd `mtf-st-dec10`、`queues/queue_st_dev31_20261210.sh`、mtf-extra-dec10 の終了後に開始、ログ `~/external/mtf_v2/logs/st_dev31_20261210.log`)。ST 完了後に balanced の図/表をスライドに反映する。
- 付録整理: バックアップ(Drive 「中間発表_岡元拓天_バックアップ_20261210_整理前」)を作成後、旧ロジット差(nat)系・自由記述・診断・移動方向の理由(推測)など16枚を削除。残し: 選択肢の文/経路の確認/回答の例/10より増やした場合/先行研究の測定/追加データのみ(q2l, v2q)/参考文献。
- スライド16(経路表)は14枚目の直後(15枚目)へ移動。
- (同日追記) 利用者指示: 12枚目は AA dev 156本(ヘッド選抜に使った動画)なので本文に明記。15枚目の表は q2l 列を太字・紺、MD の動画→質問(戻らない)を赤太字で強調、本文を結論1行に。「データを増やしたい」系の記述(今後の展望の1項目・限界の「データ数が少ない」)は削除。残課題: 10枚目の表の動画数(134/86/164/108/87)が13〜15枚目(合算)と不一致 → ST dev31+ 完了後に N=117 揃え版で13〜15枚目・10枚目を差し替える。
- 順位づけの安定性(CPU、loo_AA_q2l_20261129.jsonl の30本×320ヘッド、2000回): 15本ずつ2分割で上位10個の重なり 平均4.4/10(偶然0.3、3個以上重なる確率81%)。ブートストラップで全30本の上位10との重なり 平均7.0(5〜95%: 4〜9)。スコアは上位3個が突出(0.13,0.12,0.07)、4位以降は0.03→0.01で近接。→ 上位2〜3個は安定、4〜10位の入れ替わりはある。確認は独立データ(test/dev156)でのみ主張できる。改善策: 4課題×30本=120本のプール選抜(P10、事前登録)。
- 利用者判断: タイトルの日付は(2日開催で不明のため)入れない。先行研究は削らず、自分の成果を増やす方針。→ 新規12枚目「選んだ10個のヘッド」(位置 16〜21層、1個ずつ戻した効果は上位3個が突出; `build_dec10_head_map_figure.py`, results/figures/head_map_20261210a, 順位づけ30本の記述的図)。ページ番号を再採番(まとめ=18、付録19〜27)。次の成果追加候補: N=147 揃え+信頼区間の図(ST dev99・OC dev1-30 実行待ち)、AA test での戻すヘッド数曲線(GPU)、P10 vs AA10(AS LOO 完了待ち)。

## 2026-12-10 AA 全体での10ヘッド選び直し(Claude)
- 利用者提案: 現行10個は30本の順位づけで弱い → AA を全部選抜に使い、評価を他課題で。プロトコル `experiments/2026-12-10_aa_full_selection_protocol.md`(コミット済み): 段階1の上位40候補を AA dev 31〜186本(156本)で再採点し、段階2のスコアだけで上位10(AA10')。評価は AA test + 他課題(AA10 と同プール)で AA10 と対応あり比較。AA dev 156 は AA10' の選抜に入るので AA10' の評価には使わない。
- キュー: `queues/queue_aa_stage2_20261210.sh`(systemd mtf-aa-stage2b、mtf-extra-dec10 と mtf-st-dec10b の終了後に自動開始、見込み約3時間、出力 ~/external/mtf_v2/outputs/aa_reselect_20261210/stage2_AA_q2l.jsonl)。flow_loo.py に --heads_file を追加(既定は無効)。
- GPU 順序: mtf-extra-dec10(AS LOO 終了待ち)→ mtf-st-dec10b(ST dev99, OC dev1-30)→ mtf-aa-stage2b。その後: 段階2の解析・AA10' 凍結 → 評価ラン(未実装)。
- 追加(利用者指示「相互作用も踏まえて」): 段階3 貪欲法(`flow_greedy.py`、プロトコル追記済み): 段階2上位20候補・AA dev 31〜90本(60本)で、全遮断から1個ずつ集合に足す(S∪{c} を戻した効果が最大の c)。約4時間、再開可能。キュー `queues/queue_aa_greedy_20261210.sh`(systemd mtf-aa-greedyb、mtf-aa-stage2b の終了後、先にスモーク。GPU 未検証のコードなのでスモーク失敗なら実ランは中止)。GPU 順序: mtf-extra-dec10(終了、AS LOO 完了)→ mtf-st-dec10b → mtf-aa-stage2b → mtf-aa-greedyb。

## 2026-12-10 slide review fixes: frame-to-frame reason, slide 11 density, source line chart, attention method (Claude)
- Slide 9 (本研究の問い): added "フレーム間は、予備探索で有効ヘッドを確認できず対象外。" (basis: handoff line 27, ff x AA dev, +0.065 [-0.060,+0.190], exploratory; ST small). Slide 7 line now prefixed "元論文：".
- Slide 11: removed the "戻す" definition line; 全遮断 line now "…すべて遮断。戻す＝遮断を解除". Slide 16: image replaced (results/figures/slide_figures_20261210l/attn.png, commit 20b83b6) with x-label stating the method: attention at the answer-start position summed per segment (option text / question text), no-knockout run, mean of Action Antonym dev 156.
- New appendix slide 24 "先行研究の折れ線": composite of the paper's own Fig. 2 (cross-frame blocking, AA) and Fig. 3 (video->question, question->last etc., AA), LLaVA-NeXT-7B-Video-FT; script scripts/mtf_v2/build_dec10_paper_lines_figure.py, image results/figures/paper_lines_20261210a/paper_lines.png (commit 003c160); Japanese legends are mine, curves are the paper's PNGs from arxiv.org/html/2510.13251v2. Appendix pages renumbered (ex 25, exa 26, hm 27, refs 28; 28 slides total).
- Still pending: N=147 balanced figures after ST dev99 / OC dev1-30 runs; AA-wide re-selection stages 2-3.

## 2026-12-10 path labels on slides 13-15; frame-to-frame placement (Claude)
- Slides 13/14 body now name the path ("質問→末尾：…"); slide 15 lead = "ここまでは質問→末尾。動画→質問も同じ手順で10個を選び、比べた。"; bottom line = "質問→末尾は全課題で戻る。動画→質問はMoving Directionだけ戻らない。"
- Frame-to-frame note was removed from slide 9 (user had already deleted that line; not restored). Slide 17 outlook bullet now "動画→質問、フレーム間など他の経路でも有効ヘッドを探す". The preliminary frame-to-frame result (AA dev: +0.065 [-0.060,+0.190], not supported; exploratory) stays only in this log.

## 2026-12-10 speaker notes + slide 20 decision (Claude)
- Slide "経路の確認" (was 20) KEPT but moved to the first appendix slot (now 19), retitled "経路ごとの遮断の影響", caption "動画→質問と質問→末尾の影響が大きい。フレーム間は小さく、対象外とした。" Reason: it is our own AA dev-156 data (answer changed by single-path full block: q2l 39.7%, v2q 38.5%, frame-to-frame 19.2%) and is the direct answer to "why frame-to-frame / why q2l+v2q". Appendix now 19 経路ごとの遮断の影響, 20 選択肢の文は末尾へ, 21 回答の例, 22 10個より増やした場合, 23 先行研究の測定, 24 先行研究の折れ線, 25-26 追加データのみ, 27 選んだ10個のヘッド, 28 参考文献 (28 slides).
- Speaker notes rewritten for main slides 1-17 (spoken script + 想定質問; per-slide time targets sum to ~9:30, cumulative marked in each note) and appendix 19, 20, 22, 24-27 (old copied notes were stale). NTU RGB+D attribution kept on slide 2. Notes cite 通常の正答率 82/134 -> 79/134 from the earlier log (handoff line ~296), not re-verified this session. Slide 17's note and others reference appendix numbers above.
- Pending: N=147 balanced figures; notes for slides 13-15 and 10 must be re-checked when the equal-N figures replace the current numbers (63/95, 69/88, pooled 58/95, 20/75, 40/86; 10-slide counts).

- Speaker notes shortened (user request): spoken text ~1,800 chars, time targets sum to ~7:50 (was ~9:30). Q&A lines and the NTU attribution unchanged.

## 2026-12-10 slide 12 head-count figure extended to 160 (Claude)
- Slide 12 figure now two panels (scripts/mtf_v2/build_dec10_headcount2_figure.py, results/figures/headcount2_20261210b, commit 139db1e): left k=0..10 on AA dev 156 videos (mtf_head_count_20261205.json) plus a single random-10 point (mean of 10 layer-matched sets from hc_knock_AA_q2l: 60.3%, same as full block; random at k=1..9 NOT measured); right k=10,20,40,80,160 on 78 videos x 2 option orders = 156 evaluations (curve_q2l_20261202.jsonl): top 96.8/98.7/99.4/97.4/97.4, random mean 61.5/62.8/63.1/66.4/72.1.
- The 99.4 -> 97.4 dip is 3 of 156 evaluations (Wilson 95%: 155/156 [96.5,99.9] vs 152/156 [93.6,99.0], overlapping; the 156 are 78 videos x 2 orders, not independent). Mechanism not tested; slide/notes say so. Random at k=1..9 could be run later on GPU (not queued).

## 2026-12-10 方針再評価（Codex）
- 指導教員の「動画を使った意図が見えない」との指摘を受け、既存結果・新規計画を照合。現行の q2l 10ヘッド復元と5課題転用は、時間情報の利用を直接検証していない。動画の時間順を変えたときの出力差への固定ヘッド寄与を、新しい中心仮説案として `experiments/2026-12-10_video_necessity_reframe.md` に記録。新規GPU実験・指標変更は行わず、既存ジョブも変更していない。

## 2026-12-10 Logit Lens on top-10 heads: list check (Claude)
- User asked to check the paper's temporal keyword list and queue the experiment. Verdict in `experiments/2026-12-10_logit_lens_top10_heads_plan.md`: the paper's list is Action-Sequence-only (14 action verbs incl. on/do/up/down/close), not adequate for AA/ST without per-task lists + base-rate control. The head-level lens script does not exist; no job queued (an untested GPU job would break the serial queue). Next: write script, CPU checks, then queue after mtf-aa-greedyb.
- Slides 17-18 (training/limits) wording fixed ("動く量" = change in margin between correct and other options when q2l is blocked); user judged training content out of scope for the main talk (decision on moving it to appendix pending).

## 2026-12-10 Logit Lens queued (Claude)
- On user request inserted after the ST/OC queue: `mtf-ll-dec10` (`queues/queue_logit_lens_20261210.sh`, script `flow_logit_lens_heads.py`, CPU test passed, GPU untested; smoke inside the queue, failure does not block later queues). `mtf-aa-stage2b` restarted with busy() waiting for it. Output ~/external/mtf_v2/outputs/logit_lens_20261210/. Details/caveats in `experiments/2026-12-10_logit_lens_top10_heads_plan.md`. Next: analysis script (AA10 vs other 310 heads, paired bootstrap) after the run.

## 2026-12-10 head logit lens result + cache timer (Claude)
- Run complete (AA test 134, ST test 86): AA10 do not write order words more than layer-matched random heads (see result table in `experiments/2026-12-10_logit_lens_top10_heads_plan.md`). Do not claim the AA10 use temporal representations. Not yet on slides.
- The ST dev99 v2q run was stopped at 88/99 to run the lens first; `mtf-st-dec10c` resumes it into `dev_ST_all99_v2q_part2.jsonl` (merge both parts in analysis), then OC dev1-30, then AA stage2, greedy.
- Page cache: user asked for periodic clearing; transient timer `mtf-dropcache.timer` (10 min; recreate after reboot).
- Logit-lens second pass queued (mtf-ll2-dec10; action-word bags, all-head ranks); output logit_lens2_20261210/.

## 2026-12-10 deck check fixes (Claude)
- User removed the limits/improvement slide and swapped 背景/例. Fixed on request: slide 17 layer numbers to 1-based (16〜25, 1〜10; note too), summary "改善は検出されなかった", slide 8 "注意の接続の42%". Rendered. Still open (reported to user, not changed): slide 10 counts vs pooled counts on 14-15; page numbers (3,2 swapped; 18 missing); summary note refers to the deleted slide's note (the "why video" Q&A was lost with it); stale appendix page references in notes.
- Same three fixes applied (2026-12-10) to the user's second copy of the deck, ID 1ZXToXNK3NBkQpS-SrerFg84NZE-IMkNkT8U-EHqeWWg (29 slides); rendered, only slides 8/17/18 changed. Ask which copy is current before further edits.
- Logit-lens second pass done: AA10 show no excess of order or paper-action words; general-action excess is head 16,3 only and post-hoc. ST dev99 v2q (88 + part2 11) and OC dev1-30 done at 17:25; AA stage2 next.
- 2026-12-10 evening: in deck copy 1ZXTo... the evaluation-data table now reads 134/86/306/202/117 (header 評価動画, '別の動画で選び'), matching slides 14-15. User has since cut the 'extra data only' appendix slides (26 pages), so the pooled breakdown (306=164+142, 202=108+94, 117=87+30) is no longer on any slide.
- 2026-12-10: page numbers in deck copy 1ZXTo... renumbered to current order (26 slides; divider = 18, unnumbered). Speaker notes that cite slide numbers are now stale.
- 2026-12-10 ~18:5x: equal-N (147) figures built (experiments/2026-12-10_balanced_n147.md). Not applied to the deck (slides 9/12-14 still show unequal pooled N); apply only if the user asks.
- 2026-12-10 ~19:5x: equal-N(147) figures/numbers applied to deck copy 1ZXTo... (slides 9, 12, 13, 14 + their speaker notes), on user request. The original deck 1NO7... still shows the pooled unequal-N numbers.
- 2026-12-10 19:06 JST: all content of deck 1ZXTo... reflected into deck 12SOfG... (title now 中間発表_岡元拓天; 43 slides: main 1-17, appendix 18-42 incl. 17 older slides kept, refs 43; speaker notes updated; visual check of all pages passed). 12SOfG... is now the working deck. User asked to delete 1ZXTo...; the Drive connector cannot trash it, so the user must delete it by hand. 1NO7... was not updated.
- 2026-12-10: deck 12SOfG slide 20 restyled to match main slides (figure results/figures/path_impact_20261210a, same counts 30/60/62 of 156; footer merged into the subtitle).
- 2026-12-10 ~19:10: deck 12SOfG was found at 26 slides with new object IDs and the pre-fix speaker notes of 1ZXTo (changed outside the agent). Slides look current; notes still have stale slide references. Notes not re-applied; asked the user.
- 2026-12-10: user keeps the 26-slide structure of 12SOfG; speaker notes re-fixed and verified.
- 2026-12-10: deck 12SOfG slide 2: removed the ねらい row (and the matching sentence in its note), enlarged the remaining 3 rows.
- 2026-12-10: user hand-edited speaker notes of 12SOfG; agent smoothed the Japanese of main-talk notes (slides 3-15) and corrected two meaning slips (paper measures answer probability not accuracy; random heads do NOT restore). Re-read notes before any further edit.
- 2026-12-10 20:33 JST: AA stage2 finished (log aa_stage2_20261210.log, STAGE2 DONE). Analysis and AA10' evaluation per experiments/2026-12-10_aa_full_selection_protocol.md not yet done; greedy queue follows.
- 2026-12-10: deck slides 12/13 regrouped by option count (figures results/figures/balanced_20261210c; stats identical to 20261210b).
- 2026-12-10 ~21:15: greedy queue stopped (resumable) to run attention targets on 5 tasks x 147 videos (unit mtf-attn5, outputs/attn5_20261210); the queue restarts greedy when done. Plan: experiments/2026-12-10_attention_targets_5tasks_plan.md. Note: resumed greedy output repeats earlier 'chosen' lines (take the last per step).
- 2026-12-10 22:00: attention targets done on 5 tasks x 147 (experiments/2026-12-10_attention_targets_5tasks_result.md): Moving Direction heads attend to option text like Action Antonym (39.5 vs 40.8%), so attention targets do not explain its lower restoration; Object Count 11.8% yet restores 86%. Greedy resumed inside unit mtf-attn5 (step 1 of 10 in progress; est. finish ~01:30 Dec 11).
- 2026-12-10 (late evening; time not recorded, see git log): deck slide 16 now shows pathway-reg v3 (579 test videos; branch pathway-reg-tvbench). Blank-video check B has no result yet. See experiments/2026-12-10_slide16_training_v3.md.
- 2026-12-10 22:50: stage-2 re-ranking analyzed: AA10' shares 9/10 with AA10 (16-3 -> 17-11). experiments/2026-12-10_aa_stage2_result.md. AA10' not yet evaluated; greedy running (step 3/10).
- 2026-12-10 (late evening; time not recorded, see git log): deck: slide 16 reworded (column '経路への依存'); user swapped slides 14/15 (attention _0_133 now 14, path table _0_125 now 15); page numbers and note times aligned. Slide 17 / slide 15(path) footer wording proposals not applied yet.
- 2026-12-10 (late evening; time not recorded, see git log): attention slide (page 14) figure now in selection rank order (results/figures/attn_rank_20261210b, commit bfe7877); subtitle and note updated.
- 2026-12-10 (late evening; time not recorded, see git log): slide 16 metric changed to answer-change rate under q2l block (49/55/30/54%); training method added to notes.
- 2026-12-10 (late evening; time not recorded, see git log): user finds layer-level blocking in training not meaningful; head-level v2 readout summarized (experiments/2026-12-10_head_level_training_readout.md). Proposed showing it on slide 16; awaiting user decision.
- 2026-12-10 (late evening; time not recorded, see git log): slide 16 now shows the head-level (v2) table. v3-scale head-level condition (C3/C4) not run; offered to write its protocol for the lab server.
- 2026-12-10 (late evening): v3h plan (10-head blocking at v3 scale) written and pushed on branch pathway-reg-v3h (experiments/2026-12-10_pathway_reg_v3h_protocol.md); NOT run. Needs the lab server; run in a separate worktree there, not while another GPU job runs. Server branch pathway-reg-tvbench got a 'pathid' (pathway re-identification, base model) commit f8e871b at 23:03.
- 2026-12-10/11 (night): deck wording fixes applied at user request (summary bullet 1 and outlook 1-2, path-table footer + ST cell highlight, slide 8 'ランダムに', notes of summary and head-map slides). The proposed extra summary bullet about video->question was not requested and not added.
- 2026-12-10 23:36: greedy 4/10 steps (chosen 20-28, 19-4, 17-13, 15-5; 0-based), 4588/9300 evaluations, ETA about 03:30. Progress script scripts/mtf_v2/greedy_progress.py; user asked for periodic reports.
- 2026-12-11 01:48: greedy done (AA10g; 8/10 shared with AA10, 7 heads common to AA10/AA10'/AA10g). experiments/2026-12-11_aa_greedy_result.md. Next: held-out evaluation of AA10' / AA10g.
- 2026-12-11: AA10'/AA10g evaluation started (unit mtf-eval-headsets, 974 videos, MD first; est. 7-8 h). Outputs ~/external/mtf_v2/outputs/eval_headsets_20261211/run.jsonl, log ~/external/mtf_v2/logs/eval_headsets_20261211.log. Resume: rerun scripts/mtf_v2/queues/queue_eval_headsets_20261211.sh. Then: analyze_eval_headsets_20261211.py. Smoke (10 videos) reproduced existing AA10 margins.
- 2026-12-11 03:27: eval primary (MD 202) AA10'-AA10 = +4.5 pp, p=0.018, below the +5 pp threshold -> not supported; AA10g 11.9 pp below AA10'. experiments/2026-12-11_eval_headsets_result.md. Other 4 tasks still running (finish ~09:00).
- 2026-12-11 08:56: PC reboot stopped the head-set evaluation at 642/974 (records intact); resumed with --resume (same meta), est. finish ~11:15. systemd units are transient: after a reboot rerun scripts/mtf_v2/queues/queue_eval_headsets_20261211.sh.
- 2026-12-11: deck: attention-target slide moved to appendix (now p.25), its bullet removed from the summary (now p.16); page numbers/notes times updated. Notes of head-map slide mention MD eval (75->79%, below 5 pt).
- 2026-12-11: v3h result (branch pathway-reg-v3h 379dd40: C3-C4 acc -1.6 pt, 10-head dependence 43->23%) re-checked and put on deck p.15; summary says accuracy did not improve. experiments/2026-12-11_slide15_training_v3h.md. Open: epochs sufficiency unmeasured (monitor only at last epoch).
- 2026-12-11 (after the interim presentation): advisor's direction — no experiment without a question, outcome-to-conclusion mapping and a use. Agreement-with-original-answer does not show how wrong answers could become right; the "revise training" outlook has no experimental basis. Note: base accuracy on Moving Direction is at chance (25.0%, 108 test videos). Do not start new experiments until the user picks a question. Candidate (not started): locate where wrong answers fail (video use check, then probing at question tokens).
- 2026-12-11: method check of the advisor-suggested pathway-mix run (post hoc): primary metric measured reproduction, not improvement; by right/wrong counts mix still shows no gain. It was never put on slides and should be reported. experiments/2026-12-11_pathway_mix_method_check.md
- 2026-12-11: plan draft (not approved, not run): experiments/2026-12-11_plan_wrong_to_right.md (video use -> information probe -> targeted intervention incl. per-pathway mix -> training only if intervention works). Note: do not use 'probe correct on model-wrong cases' as a criterion (trivial for 2-choice).
- 2026-12-11: plan v2 (not approved, not run) experiments/2026-12-11_plan_v2_heads.md supersedes v1: stage 0 validates the 10 heads (attention-matched control, swapped option order). Post hoc from existing outputs: AA10 restores wrong answers as well as correct ones; blocking only AA10 gives x->o 75 / o->x 118 on 579 test (random10 4/2).
- 2026-12-11 11:15: head-set evaluation done (re-selection changes little; no reason to replace AA10). Stage 0 prepared but NOT RUN. User: stop being driven by current work; first re-establish the research question. Start no GPU job until the user agrees on the question.
- 2026-12-11: user: keep base paper + heads/pathways (deadline: thesis early Feb, results by early Jan). Flag professor-consultation points (question/claim change, success bar, scope, stop/go).
- 2026-12-11: research flow (not approved, not run): experiments/2026-12-11_research_flow_accuracy.md — head-restricted temporal (forward-minus-reversed) steering to raise TVBench accuracy; consult the advisor with results after stages 1, 2, 3. Local TVBench has only 5 tasks (1322 q); the other 5 jsons are empty and would be the unused final test set if obtainable.

## 2026-12-11 11:50 (Claude) 段階1(時間の差の注入)開始
profile(dev 50本、ラベル不使用)で τ̂ は層16が最大 → L_src=16 を正答率を見る前に固定。スモーク5本通過(β=0で出力不変)。本実行はキューで起動(commit 3706097)。

## 2026-12-11 18:45 (Claude) 段階1 dev 完了、test 実行中
dev 641本: 51.2→56.4%(β1.0、+5.2 [3.0,7.5])。β=1.0 を事前規則で選択し test(+ランダム対照)を実行中。dev は選択用で成果に数えない。experiments/2026-12-11_stage1_tai_result.md。

## 2026-12-11 22:45頃 (Claude) 利用者指示で停止
段階1 test は 533/579 本まで保存して停止(定期報告ジョブも削除)。test の集計は見ていない。再開は利用者の指示があってから、第4節の systemd-run で(--resume、残り46本・約20分)。flow_tai.py を変えると resume の meta 照合で止まるので変えない。

## 2026-12-12 01:50 (Claude) 段階1 test 完了
test 579本: 53.8→57.4%(+3.6 [1.25,6.0])、ランダム向きは52.3、注入−ランダム +5.1 [2.8,7.5]。主に AS と AA。段階2の条件を満たした。先生への相談1の時点。experiments/2026-12-11_stage1_tai_result.md。

## 2026-12-17 14:52 (Claude) 段階2開始
利用者許可(データが足りるなら入ってよい)。dev+test 1220本で C/D10/D100 vs 同数ランダム(Holm3)。ヘッド集合は正答率を見る前に固定(results/stage2_head_sets_20261217.json)。実行 `mtf-stage2-heads`(約17時間、出力 ~/external/mtf_v2/outputs/stage2_heads_20261217/、再開は scripts/mtf_v2/run_stage2_heads.sh を systemd-run、--resume)。両方終わるまで解析しない。experiments/2026-12-17_stage2_heads_protocol.md。

## 2026-12-18 09:55 (Claude) 段階2 完了
1220本(dev641+test579): C−E_C +4.41 [3.18,5.68]、D10−E_D10 +2.58、D100−E_D100 +4.45(Holm p<0.001)。ランダムなヘッドはほぼ変化なし。test のみでも C +2.72 [0.95,4.58]。課題は AA/AS/ST で上がり MD/OC は変化なし。足す量を揃えた対照は未実施(強い主張は保留)。実行ジョブなし。experiments/2026-12-17_stage2_heads_result.md、results/stage2_heads_summary_20261217.json。次: 大きさを揃えた対照・段階3前に相談2。

## 2026-12-18 11:00 (Claude) 段階2b 開始
利用者許可。C への向き/別動画/大きさ揃え対照と D90。事前固定 experiments/2026-12-18_stage2b_controls_protocol.md、集合 results/stage2b_head_sets_20261218.json。スモーク10本で段階2の C と一致(28順、差0)。実行 `mtf-stage2b-ctrl`(約16時間、出力 ~/external/mtf_v2/outputs/stage2b_ctrl_20261218/、再開は scripts/mtf_v2/run_stage2b_ctrl.sh を systemd-run、--resume)。両方終わるまで解析しない。

## 2026-12-19 17:50 段階2b 完了(JST)
- 結果: `experiments/2026-12-19_stage2b_controls_result.md`、`results/stage2b_controls_summary_20261219.json`。主4比較すべて Holm 後 p<0.05(C−C_dir +4.43、C−C_vid +5.29、C−E_norm +4.41、D90−E_D90 +1.52)。C は段階2と全順一致。
- 次: 相談2(教授)→ 段階3(C、β=1.0、未使用データ=TOMATO、アダプタ要)。実行中のジョブなし。

## 2026-12-19 18:30 段階3の準備(TOMATOアダプタ+スモーク通過)
- flow_heads_tomato.py、log: experiments/2026-12-19_stage3_tomato_adapter_smoke.md。本番は未実行。次: 事前登録(人数・主解析)。

## 2026-12-19 22:40 logit lens 完了
- experiments/2026-12-19_lens_result.md。注入効果は層20〜28で最大、足した量は順逆の差の約4〜5割(課題によらず一定)、課題差は T(時間情報の効き)で決まる。次: 注入層を分けた正答率(要事前固定)。ジョブなし。

## 2026-12-20 12:30 層分け注入 完了
- experiments/2026-12-20_layer_split_result.md。G1 +1.3, G2 +3.3, G3 +3.5(単独、Holm後すべて有意)。C−L1 +0.2(不要)、C−L2 +1.4、C−L3 +2.1。効果は層17〜20に集中。ジョブなし。次: 同層ランダムヘッド対照。

## 2026-12-21 03:00 勾配探索をキューに投入(学習は不可: 学習機は利用不可)
- experiments/2026-12-21_grad_search_protocol.md(事前固定)。run_stage6_gradsearch.sh が stage5 の終了を待ち、スモーク→検証(ゲート)→探索→評価を実行。unit: mtf-stage6、出力 ~/external/mtf_v2/outputs/stage6_gradsearch_20261221。
- 有効経路セパレートは利用者が「失敗」と判断、後日報告(こちらでは再実験しない)。再学習(蒸留)は学習機が使えるまで保留(計画: experiments/2026-12-21_grad_head_search_plan.md)。

## 2026-12-21 04:20 同層ランダムヘッド対照 完了
- experiments/2026-12-20_samelayer_result.md。L1−R̄ +5.93 [4.42,7.45]、R̄−A −0.22。選んだ7ヘッドに意味がある(層だけではない)。先の「全ヘッドでも同じ」説明は B_all/D100 が C を含むため訂正。
- 勾配探索(mtf-stage6)が自動で開始済み: スモーク通過(logit差0.055)、検証実行中。

## 2026-12-21 12:50 勾配探索 完了 → TOMATO の条件 X=G30 に確定
- experiments/2026-12-21_grad_search_result.md。G30−C +1.22 [0.33,2.20] Holm 0.026、G30−RG30 +6.77、G10−C +0.33(n.s.)。集合 results/stage6_sets_grad_20261221.json(SHA 4756f86b…)。
- 次: TOMATO(全1484問、約22h)を事前登録どおり実行。X_dir の対照をアダプタに追加後、スモーク→本実行。

- 2026-12-21 Claude: 卒論本文を熊本大学テンプレート(kupaper, \senior)で thesis/main.tex に執筆(TVBench 上の実施済み実験: 層注入、ヘッド注入、対照、択数別、層分解、同層ランダム、logit lens、勾配探索。TOMATO・結論・謝辞・氏名・日付は未記入)。図は scripts/thesis/make_figs.py(results/*.json から)。ビルド: テンプレートの kupaper.cls, jtygm.sty を同じ場所に置き platex→pbibtex→platex×2→dvipdfmx(~/external/thesis_build)。docs/thesis_draft_ja.md は旧下書き。

- 2026-12-21 21:55 Claude: ユーザー指示で TOMATO 段階3(mtf-tomato)を一時中断。約543行(メタ+約542問)まで完了、精度は未閲覧。再開: `systemctl --user reset-failed mtf-tomato 2>/dev/null; O=~/external/mtf_v2/outputs/stage3_tomato_20261221; systemd-run --user --unit=mtf-tomato -p WorkingDirectory=$HOME/res_mtf_local -p StandardOutput=append:$O/queue.log -p StandardError=append:$O/queue.log bash $HOME/res_mtf_local/scripts/mtf_v2/run_stage3_tomato.sh`(自動で --resume)。進捗報告の cron は削除、ページキャッシュ解放済み。

- 2026-12-22 Claude: 利用者指示「TOMATO が終わったら、G30 の各ヘッドの貢献度と序列を確認」。計画 `experiments/2026-12-22_g30_head_contribution_plan.md`(未実行、TOMATO 完了後・GPU は1ジョブのみ)。

- 2026-12-22 10:30 Claude: **TOMATO 段階3 完了**(1484/1484、除外0、解析は完走後1回)。X(G30)−A = +0.88 点 [0.28, 1.51]、クラスタ符号反転 p=0.0042。区間が (−2,+2) に収まる(小さい効果)。空の対照 −0.19 [−0.53, +0.15] 良好、A=28.45% は偶然 19.9% 超、回答変化 8.6%。結果 `experiments/2026-12-22_stage3_tomato_result.md`、集計 `results/stage3_tomato_summary_20261222.json`。mtf-tomato 終了、実行中ジョブなし。次: G30 ヘッド貢献度(計画 2026-12-22_g30_head_contribution_plan.md)。

- 2026-12-22 TOMATO 選択肢数別(探索的): experiments/2026-12-22_stage3_tomato_result.md 追記、results/tomato_by_noptions_20261222.json。n=4/5/6 で X−A=+0.7/+0.9/+0.5(同程度)、n=3 のみ +6.5(56問)。『選択肢が多いせい』は支持されない。

- 2026-12-22 先行研究の評価形式を確認: experiments/2026-12-22_prior_work_option_format_check.md(ヘッド加算介入は2択のみ確認。要約由来の項目あり)。

- 2026-12-22 TVBench 4択の入れ替わり集計(CPU): experiments/2026-12-22_tvbench_4option_transitions.md。MDは答え文字に強い偏り(Aをほぼ選ばない)、4択は ×→○:○→× が約1.2〜1.4倍で2択(約3.6倍)より弱い。次は4択の2択化(GPU、TVBench)。

- 2026-12-22 21:18 TVBench 4択の2択化(MD+OC 379本)実行中: plan experiments/2026-12-22_pairwise_tvbench_plan.md、出力 ~/external/mtf_v2/outputs/pairwise_tvbench_20261222/run.jsonl、unit mtf-pairwise2(約3.2h)。完走後に scripts/mtf_v2/analyze_pairwise_tvbench.py を1回だけ。それまで精度は見ない。

- 2026-12-23 00:00 TVBench 4択の2択化 完走・解析済み: experiments/2026-12-23_pairwise_tvbench_result.md。G30−A=−0.13 [−2.77,+2.51](MD/OC、379本)。2択にしても効かない→形式(択数)説明は不支持、課題の性質が候補(未検証)。事前登録の読みは『不確定』。次: G30 各ヘッドの貢献度(GPU空き)、卒論に反映。

- 2026-12-23 TOMATO 課題×択数の再集計(探索的): 同じ課題内で択数が増えるほど効果が小さい(Direction n3 +6.1→n5 +2.4→n6 +1.4→n7 −1.6、ShapeTrend n3 +7.4→n5 +4.7→n6 +0.1)、Rotation/VelocityFrequency/Count は0付近。先のMD/OC 2択化の『形式ではない』は撤回。TOMATO Direction+ShapeTrend n>=5 の570問を2択化して実行中: plan experiments/2026-12-23_tomato_pairwise_plan.md、unit mtf-tomatopw、出力 ~/external/mtf_v2/outputs/tomato_pairwise_20261223/run.jsonl(約3.5h)。完走まで精度を見ない。

- 2026-12-23 追加実験を連鎖: mtf-tomatopw(TOMATO 2択化)完走後に mtf-dispersion が自動で開始(スモーク2問→168問、plan experiments/2026-12-23_option_dispersion_plan.md、出力 ~/external/mtf_v2/outputs/dispersion_tomato_20261223/)。2択化の解析は完走後に scripts/mtf_v2/analyze_tomato_pairwise.py を1回だけ。

- 2026-12-23 訂正: 上の mtf-dispersion の自動連鎖は取り消し(ユーザー指示: 次の実験は TOMATO 2択化の結果を見てから決める)。mtf-dispersion は停止済み。分散実験(plan experiments/2026-12-23_option_dispersion_plan.md、runner scripts/mtf_v2/run_dispersion_tomato.sh)は準備済みで、2択化の結果に応じて起動するか決める。

- 2026-12-23 18:30 TOMATO 2択化 完走・解析済み: experiments/2026-12-23_tomato_pairwise_result.md。2択 G30−A=+2.37 [+1.05,+3.70]、同じ570問の多択 +1.74、差 +0.63 [−0.85,+2.10](ns)。TVBench の +5.9 は回復せず→択数だけでは説明できない。次: 問題ごとの Δ の大きさ・向き・逆再生感度の診断(plan 改訂)。

- 2026-12-23 18:36 Δ関連性診断(570問、order 0)実行中: unit mtf-dispersion2、plan 改訂は experiments/2026-12-23_option_dispersion_plan.md 末尾、出力 ~/external/mtf_v2/outputs/dispersion_tomato_20261223/run.jsonl(約2h)。スモークで一次見積もりと実際のマージン変化が近いことを確認(2問)。完走後に解析スクリプトを書いて1回だけ実行。

- 2026-12-23 21:20 Δ関連性診断 完走・解析済み: experiments/2026-12-23_dispersion_result.md。実際のマージン変化は一次見積もり(ρ.95)と順−逆マージン差 d(ρ.86)でよく説明される。d>0.2 の問題では G30 が +6〜7 点(2択/多択とも)、d<−0.2 では0〜−2点(事後・探索的)。平均 d は約0なので TOMATO 全体の効果が小さい。次: ラベルなしで『順序が支持する選択肢』が正解かを測る(全選択肢の対数確率)。

## 2026-12-24 16:30 G10 TOMATO pairwise 完了(Claude)
570/570。G10−A +1.05 [0.00,+2.11] p=0.071(事前登録の読み: 不確定)、G30−A +2.37、G10−G30 −1.32 [−2.07,−0.62]。d>0.2 で G10−A +4.64 [+2.24,+7.14](事後)。A は G30 実行と一致。詳細 experiments/2026-12-24_g10_tomato_pairwise_result.md。GPU 空き、cron 削除済み、キャッシュ解放済み。次: G30 ヘッド貢献度計画、論文への反映。

## 2026-12-24 22:30 計画のみ(Claude): MD 左右反転+時間の対照ベクトル介入
experiments/2026-12-24_md_flip_contrast_plan.md(未実行、GPU は mtf-headcontrib 完了後)。実装: 反転用の探索・評価スクリプト、診断ゲート。稼働中: mtf-headcontrib(21:42 開始、約7時間)、cron ab23aab0。

## 2026-12-24 22:50 キュー追加(Claude)
mtf-headcontrib(稼働中、約明朝5時完了)の後に mtf-ceiling(待機中、run_contrast_ceiling.sh: スモーク→MD 232本(時間・左右反転)→TVBench 613)が自動開始。計画 experiments/2026-12-24_contrast_ceiling_plan.md、解析 scripts/mtf_v2/analyze_contrast_ceiling.py(合成データで試験済み、実データ未実行)。出力 ~/external/mtf_v2/outputs/contrast_ceiling_20261224/。MD 左右反転の注入計画(2026-12-24_md_flip_contrast_plan.md)はこの診断のゲート通過が条件。

## 2026-12-25 08:30 G30 ヘッド貢献度 完了(Claude)
570/570。split-half ρ a=0.87, b=0.76(通過)。加法性比1.03。L19H4+L20H28 で37%、上位5で56%、層17〜20で66%。ランダム単独は≈0。詳細 experiments/2026-12-25_g30_head_contribution_result.md、results/headcontrib_summary_20261225.json。mtf-ceiling(診断)が自動開始済み(MD→TVBench613)。次: 上位少数ヘッド集合の TVBench 評価(探索的)、卒論更新。

## 2026-12-25 10:35 対照天井診断 完了(Claude)
TVBench613: 出力レベル対照 C2(α=1)67.5% ≈ G30 67.2%(差 −0.33 [−0.82,+0.16]、同等)。C1(差のみ)72.5%。MD: 時間反転・左右反転とも偶然水準(左右反転 C1 19.0%、d −0.056 [−0.081,−0.031])→ MD 左右反転注入は事前基準により実行しない。詳細 experiments/2026-12-25_contrast_ceiling_result.md。次: TOMATO ペアワイズ570問で同じ出力レベル比較、論文の主張再設計(精度面のヘッド優位は主張しない、局在が価値)。

## 2026-12-25 12:05 TOMATO 出力レベル対照 完了(Claude)
570/570。G30−C2 = +0.44 [−0.09,+1.01](同等)。C2−A +1.93、G30−A +2.37。C1 は不安定(全体 −0.8、ShapeTrend −10)。TVBench と TOMATO の両方で、ヘッド注入と出力レベル対照は精度同等。詳細 experiments/2026-12-25_contrast_ceiling_tomato_result.md。GPU 空き、cron なし。次: 論文の主張再設計、先生への相談点、(任意)上位ヘッド遮断実験。

## 2026-12-25 23:45 ヘッド必要性(注入側除去)実験を開始
- 計画: experiments/2026-12-25_head_necessity_plan.md(主解析=G30−R5平均 vs G30−T5、閾値±2点)。スクリプト flow_necessity_tvb.py / run_necessity_tvb.sh。
- 実行中: systemd --user unit mtf-necessity、TVBench 613問、約4.8時間、出力 ~/external/mtf_v2/outputs/necessity_tvb_20261225/run.jsonl(再開は同じ run_necessity_tvb.sh、--resume 自動)。
- 解析は「== finished」後にのみ行う(途中の精度は見ない)。

## 2026-12-26 00:35 necessity 実験を一時停止(ユーザー依頼)
- mtf-necessity を停止。run.jsonl は 64動画分(行数65=meta+64)。再開: `systemd-run --user --unit=mtf-necessity --working-directory=$HOME/res_mtf_local $HOME/res_mtf_local/scripts/mtf_v2/run_necessity_tvb.sh`(--resume 自動)。解析は完走後のみ。

## 2026-12-26 08:25 ヘッド必要性実験 完走・解析
- 結果: experiments/2026-12-26_head_necessity_result.md、results/necessity_tvb_summary_20261226.json。主解析 D=+1.76 [+0.73,+2.81] → 事前登録の読み「未確定」。T5のみで G30利得の約74%、層17〜20のみで約82%(十分性は強め、必要性は弱い)。unit mtf-necessity 終了、cron削除、page cache消去済み。

## 2026-12-26 d 区間別の利得分解(記述的)
experiments/2026-12-26_d_bins_decomposition.md。TVBench: 総利得+9.3、負のd区間で−2.5(相殺約27%)、純+6.8。TOMATO: |d|≤0.2が62%で希釈、純+2.4。区間別効果を入れ替えるとデータ間の差はdの分布で説明される。

## 2026-12-26 ラベルなし改善(順序アンサンブル)探索+TOMATO検証(CPUのみ)
experiments/2026-12-26_label_free_ensemble_{plan,result}.md。TVBench探索: ゲート規則は常に足す場合を超えず(AUC≤0.67)。順序アンサンブルC2: TVBench 69.7、TOMATO 59.1。TOMATO主解析(C2アンサンブル−介入なしのアンサンブル)+2.46 [+0.72,+4.23]、順ごとC2との差+0.53(未確定)。

## 2026-12-26 14:35 複数ビュー対照の計測を開始(ラベルなし改善の探索)
- 計画 experiments/2026-12-26_multiview_contrast_plan.md、runner run_multiview.sh(unit mtf-multiview)。TVBench 613(約2.4h)→ TOMATO 570 の順に収集のみ。TOMATO はルール固定前に解析しない。出力 ~/external/mtf_v2/outputs/multiview_{tvb,tomato}_20261226/。再開: 同じ runner(--resume 自動)。
- 先行: ラベルなしゲートは逆再生のみでは効かず(AUC≤0.67)、順序アンサンブルのみ有効。

## 2026-12-26 19:35 複数ビュー対照 完了(ラベルなし改善の探索 1回目の結論)
experiments/2026-12-26_multiview_result.md。TOMATO 主解析(RSH−R)+0.35 [−0.50,+1.25]=未確定。シャッフルのみでも位置デバイアス比 +1.75(TOMATO)/+4.08(TVBench)。ビュー追加の改善なし、ラベルなし分離は見つからず。mtf-multiview 終了、cron削除、page cache消去済み。次: 有効経路セパレートの事前登録計画。

## 2026-12-27 13:30 有効経路セパレート(種類ごとの分離)の実行を開始
- 事前登録 experiments/2026-12-27_pathway_separation_plan.md(スモークで IF の無作為対照が数を揃えられないと判明し、対照を ko_VQ/ko_QL/only_IF に限定。実行前に修正をコミット)。コード pathway_sep_masks.py、flow_pathway_sep.py、run_pathway_sep.sh、CPUテスト通過。スモークは full/effective が過去結果と一致、再現的(差0)。
- 実行中: unit mtf-pathsep、AA 320問、約31秒/問(約2.7時間)、出力 ~/external/mtf_v2/outputs/pathway_sep_20261227/run.jsonl。再開: 同じ run_pathway_sep.sh(部分を run_part_* に退避し --done_from で再開)。解析は「== finished」後のみ。
- 第2段階(TOMATO検証)は第1段階の解析後に別途事前登録。

## 2026-12-27 17:10 有効経路セパレート 完走・解析
experiments/2026-12-27_pathway_separation_result.md、results/pathway_sep_summary_20261227.json。320/320、parity一致、無作為対照の数は完全一致。事前登録: D_VQ +0.387 [+0.199,+0.574] Holm p=1.5e-4(VQ は無作為より必要)、D_QL +0.02(区別できない。ただし事後記述で |Δm| 3.09 と大きく双方向)、陽性対照通過。どの条件も effective を上回らず改善候補なし。mtf-pathsep 終了、cron削除、page cache消去済み。次: TOMATO 再現確認の要否と層帯分割の事前登録。

## 2026-12-27 22:35 一部入れ替え実験(やり直し)を開始(ユーザー指示「B の後に A」)
- 計画 experiments/2026-12-27_pathway_swap_plan.md(層ごとに抜く数=足す数、VQ/QL保護の副条件、達成率を報告。スモークで parity 一致、達成率約27%)。unit mtf-pathswap、AA 320問、約26秒/問(約2.3時間)、出力 ~/external/mtf_v2/outputs/pathway_swap_20261227/run.jsonl。再開は run_pathway_swap.sh。解析は完走後のみ。
- 先行(12-27 セパレート): VQ は無作為より必要(+0.387 nat)、QL は影響大だが方向が逆で相殺、改善候補なし。
- 次(B完了後): A(精度改善の本筋、TOMATO 事前登録)。提案はチャットで提示済み。

## 2026-12-28 00:50 一部入れ替え(やり直し)完走・解析
experiments/2026-12-28_pathway_swap_result.md、results/pathway_swap_summary_20261228.json。320/320、parity一致、層ごと接続数は effective と一致、達成率26.8%。主解析: swapA −0.989 nat、swapP −0.772 nat(どちらも悪化、Holm p<1e-30)。入れ替えは無作為遮断(ずれ1.843)と区別できず。教授の仮説は AA で支持されず(層配分を直しても)。B 終了。mtf-pathswap 終了、cron削除、page cache消去済み。次: A(精度改善、TOMATO 事前登録)。

## 2026-12-28 12:50 方針: ヘッド+Map the Flow を軸に固定。正答率を評価のベースに(ユーザー指示)
- 一部入れ替え(やり直し)は否定的結果で終了(2026-12-28_pathway_swap_result.md)。種類分離・入れ替えは付録扱い。新しい枝は広げない。
- ヘッド遮断を正答率で測る実験を開始: 計画 experiments/2026-12-28_head_knockout_accuracy_plan.md(top10 q2l ヘッド遮断 vs 層一致の無作為ヘッド×3、AS250+ST136=386動画、2択、順平均、実用閾値2点、陽性対照 q2l_all)。スモークで base が注入実験の clean と一致。unit mtf-headblock、約22秒/動画(約2.4時間)、出力 ~/external/mtf_v2/outputs/headblock_acc_20261228/run.jsonl、再開は run_headblock_acc.sh(--resume)。解析は完走後のみ。
- 多肢選択と自由記述の整理: experiments/2026-12-28_format_summary_mc_vs_open_ended.md。

## 2026-12-28 15:05 ヘッド遮断(正答率)完走・解析
experiments/2026-12-28_head_knockout_accuracy_result.md、results/headblock_acc_summary_20261228.json。386/386(AS250+ST136、2択、順平均)。主解析 D=+7.47点 [+3.89,+11.05](top10低下7.12、無作為平均−0.35)→ 事前登録の読み「必要(下限>+2)」。陽性対照(q2l全ヘッド)+8.94で成立。課題別 AS +5.5 [0.7,10.5]、ST +11.0 [6.3,15.7]。注入(十分性)と対で局在の根拠。mtf-headblock 終了、cron削除、page cache消去済み。次: 自由記述 第1段階(open_ended_accuracy_plan.md、スモーク→全動画)、論文反映。

## 2026-12-28 23:40 Claude: 自由記述 第1段階完了(ゲート未達)
- 1220/1220 完走。ゲート通過 2/5(MD, OC)<3 → 第2段階は実行しない。AA/AS/ST は照合率 14〜23%。MD は normal でも偶然(50%)、OC は normal 49.7% / black 23.8% / rev 19.7%(動画依存あり)。
- 結果: experiments/2026-12-28_open_ended_stage1_result.md、results/oe_gen_stage1_summary_20261228.json、解析 scripts/mtf_v2/analyze_oe_gen.py、起動 run_oe_gen.sh。生成文(run.jsonl)は局所のみ。
- 次: CPU で照合失敗の原因分離(探索扱い)、OC 限定の探索的ヘッド遮断を教授相談の論点に。GPU は空き。

## 2026-12-29 03:45 Claude: 動画入れ替え評価 第1段階完了(ゲート通過)
- 841/841 完走。交差一致 AA 0.739 [0.700,0.778]、AS 0.798 [0.760,0.833](偶然 0.5)。自分の動画>黒画面 AA 0.787、AS 0.723。順序反転に勝つ割合は約 0.59〜0.60(時間順序の手がかりは弱い)。ゲート2課題とも通過。
- 計画 experiments/2026-12-29_video_swap_plan.md、結果 experiments/2026-12-29_video_swap_stage1_result.md、results/vidswap_stage1_summary_20261229.json。生成物の run.jsonl は局所のみ。
- 次: 第2段階(q2l top10 遮断 vs 層一致の無作為、陽性対照 q2l_all)。遮断の行を答え位置へ一般化する実装とスモークが先。AS→AA の順。GPU は空き。

## 2026-12-30 22:35 Claude: 動画入れ替え評価 第2段階(ヘッド遮断)完了、陽性対照が不通過=無効
- AS 336 / AA 320 完走、base は第1段階と一致。q2l_all の低下 +0.30 [-0.46,+1.22](基準 ≥+2 を満たさず)、D=+0.36 [-0.15,+0.97]。解析の "equivalent" は無効(陽性対照不通過)。
- 結果 experiments/2026-12-29_video_swap_stage2_result.md、results/vidswap_stage2_summary_20261229.json、scripts/mtf_v2/analyze_vidswap_block.py。
- 結論範囲: 動画入れ替え評価は評価として成立するが、q2l 遮断の必要性の評価には使えない。必要性の主張は MC(D=+7.47点)で維持。
- 次: 動画→答え行も遮断した上での q2l 遮断(探索、別事前登録)、または注入を交差一致で測る。GPU 空き。
