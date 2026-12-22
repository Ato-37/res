# TVBench 4択(MD/OC)の2択化 計画(結果を見る前に固定、2026-12-22)
## 問い
4択で G30 の改善が小さいのは、形式(択数)のせいか、課題の性質のせいか。2択(正解 vs ランダム誤答1つ)にしたとき G30 は効くか。
## 設計
- コホート: TVBench の Moving Direction 232 + Object Count 147 = 379本(dev+test 全て、split SHA d8a689bf…)。cohort.json SHA 693fe871…、sets3.json(C, G30, RG30 のみ)SHA d0c95062…。
- 2択化: 各動画で誤答から1つを一様乱数(hash(seed=20261223|task|video) で決定的)で選ぶ。正解を A / B に置く2順を測る。選んだ誤答は記録。
- 条件: A(介入なし)、C、G30、RG30(G30 と同じ層数・ノルムを合わせたランダムなヘッド、対照)。β=1.0、fp32 lm_head、8フレーム、プロンプトは既存と同じ。
- 主解析(1つ): G30−A、2択正答率(2順の平均)、379本プール、単位=動画。bootstrap 95%、符号反転検定(20000)。判断線 δ=2 点: 下限>+2 ⇒ 形式(択数)が効果を決める。区間が(−2,+2)内 ⇒ 形式のせいではない。それ以外は不確定。
- 副次(記述・補正なし): 課題別、C−A、G30−RG30、×→○/○→×。
- 限界: 誤答1つの抽出に依存(1回)。2択化後の A は元の4択の A と直接比較できない。探索的な追加実験。MD は介入なしで答え文字に偏りあり(2択化で A/B の2順平均により位置の偏りは相殺される)。
## 実行
run_pairwise_tvbench.sh(--resume 可)。作業量: 379本×2順、スモークで約30秒/動画(見積もり)→約3.2時間。
## 実行記録
- スモーク(21本、同じ構成。中断。精度は見ていない): 2択・2順・誤答記録を確認。
- 本走: systemd unit mtf-pairwise2、2026-12-22 21:18 JST 開始(最初の mtf-pairwise は作業ディレクトリ誤りで即失敗)。再開コマンド: systemd-run --user --unit=mtf-pairwise3 --collect --working-directory=/home/ato121/res_mtf_local bash /home/ato121/res_mtf_local/scripts/mtf_v2/run_pairwise_tvbench.sh
- 解析: scripts/mtf_v2/analyze_pairwise_tvbench.py(合成データで動作のみ確認)。完走後に1回だけ。
