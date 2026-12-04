# 実験再開（2026-12-05）

00:52 JSTに引き継ぎを読み、00:57頃に再開準備。利用者の再開指示により12/4 23:30の停止を解除。開始時HEAD4975424、branch local-mtf-5070ti-20261121。WSL RTX5070Ti16GB、CUDA12.8/torch2.11.0+cu128/transformers4.40.0、GPU空き14993MiB、OS available約20GiB、研究プロセスなし、保存空き758GiBを確認。

## 固定条件と順序

順序追試はAA134/ST86完了し独立監査も完了（別ログに数値を保存予定）。再推論しない。token_drop_20261204_231907.jsonlは5/8完全行、破損・failure・重複0、SHA256 06f0ae3c5ece115c31c1a4753512ce4e5f9595c16b95c92676605bc54cdfd8f0。未完効果は見ず構造だけ確認。

1. 同じAA dev位置120–127、8動画×3反復、4条件の残り3本を新しいshardへ実行。
2. 8本すべてを集約前にcohort、同一メタデータ、重複、全反復parity・有限値を検証。
3. q2l AA dev156の固定順位ヘッド数4–10。追加のヘッド・層探索なし、既存全遮断/5/10と回答parityを確認してから解析。

GPUは単一serviceの直列queue。新規ファイルはxモード、既存結果を上書きしない。予想はtoken残り数分〜10分程度＋モデル読込、headcountは計画時約1時間（実測で更新）。メモリのキャッシュ解放はrunner既存処理を維持。

## 再開機能の変更

元runnerには再開機能がないため--done-fromを追加。凍結cohort/config/model/split/library hashの一致、完全行、failure拒否、条件と反復数をCPU検証し、元enumerateのrow_indexを保持してdoneのみ飛ばす。数値計算・マスク・条件回転・timing区間は変更なし。コードhash変更は各sourceの旧script hashとともにmetadataへ保存。独立diff監査で重大不備なし。人工CPUテストで重複/途中行/失敗/範囲外/設定不一致/反復不全の拒否と条件回転保持を検証、py_compile/bash -n合格。

基準は12/4の文章計画の事後改訂をそのまま維持：回答一致、margin差<=0.02nat、no-op<=1e-4。全語彙logit差0.05の旧不合格は取り消さず、今回1e9で追加gateを無効化する既存引数を変更しない。前の旧2/8は混ぜない。今回も5+3に中断をまたぐため速度比較は小標本の探索に限定する。

## 実行コマンド

`systemd-run --user --unit=mtf-resume-dec05 /bin/bash scripts/mtf_v2/queues/queue_resume_20261205.sh`（作業ディレクトリはactive worktree）。service起動後に実状態を追記する。

## 並行作業

Google Slidesは既存テンプレートを維持。順序追試を12/14/15/16とノートへ、ヘッド数は完了後11へ。元論文名・モデル名・TVBench、演技重複、v2qの脆弱性を維持し、最終全ページ画像で確認。

## 起動確認

00:57:23 JSTにmtf-resume-dec05.serviceを起動（systemd記録で補正）。active/running、MainPID1228338。独立監査でtokenのmerge/analyzer失敗がset-eで独立head-countまで止める問題を指摘され、起動前にtoken段全体をifのAND連鎖で捕捉するよう修復。科学的ゲートの合否や閾値は変えない。

## 01:28 JSTチェックポイント（未完効果は未閲覧）

head-countは95/156本まで進行。GPUジョブは1つ、OS available約18GiB、ファイルcache解放を定期実施。完走後だけsummaryと独立audit_head_count.pyを読む/実行する。監査器はbaseline/full/top5/top10の実回答不一致やtieも拒否し、cohort/条件exact一致と旧無作為・単独遮断件数まで独立再計算する。AST/compile確認済みで本データ監査は未実行。

Slidesは34ページ（本編16）へ反映中。順序追試は12/14/15/16/補足30、token方法31・時間32。元非表示は33/34。全ページ最終描画はhead-count更新後に一括実施し、今は未完了。完成/SSSとは扱わない。4図（主test2・順序・token）を公開集計から再生成して画素一致。

作業ファイルは /tmp/mtf-slides-dec05/。source.jsonは31枚の編集前snapshot、clone/追加後の最終取得はまだ。build_head_figure.py とbuild_talk_track.pyは完走summaryとparityを要求するため未実行。head-count後11を更新し、最後に全34枚のfresh read/parse/check/render、rootと独立画像監査。最終化前のスライド途中画像を成果物扱いしない。

現在のモデル重み3shard（計約13.16GiB）をSHA256で読み、ローカルHugging Face download metadataの各etagと一致、3shard同じ記録commitを確認。config/index hashは現token実験metaと照合する。これは現在のローカルbytesとローカル記録の一致であり、remote metadataはfetchしておらず、過去runのin-memory weightsの遡及証明ではない。重みは公開せずハッシュ集計のみ results/mtf_current_checkpoint_hashes_20261205.json。監査コードaudit_checkpoint_files.py。

## 01:37 JSTの図の修復

厳格チェックで旧Knockout図が質問同士を一律の因果遮断に見せる誤りを発見。動画/質問区分内は上三角のみ灰、単一末尾のself-edge白、q2lだけ赤−∞へ修正。右320セルの青10個は凍結選抜JSONを読み描画。因果方向とセル位置を別agentが独立監査し一致。native本文で行=受け手/列=送り手を明示。build_causal_mask_slide_figure.pyのmatplotlib図を5枚目の既存画像スロットへ置換し、テンプレートを保持。全体レイアウトの最終描画はhead-count後。
