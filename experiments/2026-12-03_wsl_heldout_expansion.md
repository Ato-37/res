# WSL heldout expansion, fixed before test outputs
2026-12-03. User explicitly moves test execution to WSL.
Freeze previously selected AA top10 for q2l and v2q. All test videos: AA134, ST86; one question/video; no outcome-dependent exclusion or interim analysis. Main endpoint per video: mean absolute margin deviation of 10 layer-matched random restores minus absolute deviation of top10 restore. Primary q2l AA; other 3 pathway/task contrasts secondary with Holm correction across all four. Report video bootstrap95, paired t, signed margins, correct counts, baseline agreement, and positive control whole-path absolute margin shift. Practical threshold for primary 0.3 nat provisionally inherited from answer-margin endpoint, require sensitivity and dev-based validation before equivalence claim; no equivalence conclusion without justified threshold. Fixed N is entire available test, precision/power limitation reported. Only inspect completion/failures until whole cohort done. Seeds random777, bootstrap0. BF16 model/fp32 lm_head; existing eager mask, 8 frames. Clear file cache every 2 videos outside forward; CUDA cache each forward. Unique outputs; no overwrite. Local protected data only.

## 起動訂正とスライド更新
初回nohupはプロセスが継続せずqueue.logも空だった。監視可能な実行セッションでqueue.shを再開。devスモーク1本完了（107.96秒の採点部分）、q2l AA testのモデルロード開始を確認。途中効果は解析していない。中間発表スライドはユーザー評価を受け本編12＋補足3へ再構成。全15枚画像を確認し、長いタイトル2つの文字サイズを修正。全15枚に話す要点と想定質問等のノートを追加。

## 2026-12-04 再開
前日ユーザーのstopによりq2l AA35/134完了で停止。35動画の一意性と全条件の記録を検証。ユーザーの再開指示で同じ設定のキューを再実行し、done_fromで35本を除外。残りは新しい *_resume20261204.jsonlへ出力。後続はq2l ST86、v2q AA134、v2q ST86。動画2本ごとのファイルキャッシュ解放を継続。モデルロードに入ったことをログで確認。

## 2026-12-04 発表構成の改善
Google Slidesの実測例→全動画の比較という順に変更。AAの回答変更率と同層ランダム対照を強調し、STの転用は一段下に整理。事前の主解析はマージンずれ差であること、AAの効果1.91 [1.65,2.17]と0.49 [0.23,0.76] natを画面に明記。全15枚を画像で目視。未完走testの結果は加えていない。

## 2026-12-04 グラフ再生成と文章削減
保存JSONLと公開済み集計から、回答変更率、位置選択数、ヘッド復元曲線をmatplotlibで生成。元論文Table EとTable3の転記値は研究測定と区別。図の生成コードと元ファイルSHA256のmanifestを保持。グラフはネイティブ棒・線から生成画像へ置換。本文20–26pt、見出し22–26ptを中心に短縮。小さな出典は維持。原論文が経路を特定し卒研は経路内のヘッドを検証する話の流れへ編集。

## 2026-12-04 スライド再評価への対応
出典の誤表示を修正。ST69動画の回答変更率を保存出力から再計算し主結果へ追加（q2l 全遮断23.19%、上位10 5.80%、ランダム23.19%、v2q21.74/13.04/22.32%）。AA/ST主解析4つの効果と補正区間を画面に明記し、API読み直しで反映を確認。matplotlibの図・0線付き区間・層範囲とノートを整備。全15枚画像を確認し、タイトル折返しや図と本文の重なりを修正して再確認。途中testの効果は見ていない。生成コード rebuild_presentation_review.py。

## 2026-12-04 表示整理
ユーザー指示により短い見出し、本文の通常ウェイト、グレー基調のデータ図、フッターと画面リンクの削除へ変更。出典は参考文献とノートに残した。元の実験数値・補正区間は保持。グラフ再生成コードの色指定を更新。全15枚を画像で点検し、タイトルと主結果の注記を再確認。testの途中効果は解析していない。

## 2026-12-04 参考デッキとの整合
ユーザー指定の参考デッキの説明、遮断図、経路図、結果表を直接確認。全面白黒化を訂正し、復元条件は青、対照は灰、遮断/誤答は赤という意味に限定して配色を再生成。元テンプレートを隠す下部の白図形を削除し、罫線とロゴを復元。数値を変更せず図の再生成コードの色指定を更新。全15枚画像で配置を確認。参考デッキ自体は変更していない。
