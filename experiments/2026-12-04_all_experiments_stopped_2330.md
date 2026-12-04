# 全実験の停止（2026-12-04 23:30 JST）

利用者の「全ての実験を停止して」に従い、`mtf-headcount-dec04.service` と `mtf-orderswap-dec04.service` を停止。両サービス inactive。WSL実プロセス一覧で実験・待機キューなし、nvidia-smiのcompute-apps一覧は空、関連する実験タイマーなしを確認した。既存のmtf-followup-dec04.serviceはfailed状態で実行中ではない。

途中出力は保持する。停止後に効果の解析、追加推論、スライドへの結果反映は実施しない。新たな明示的な再開指示があるまでキューを起動しない。
