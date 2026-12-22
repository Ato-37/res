# 先行研究の評価形式の確認(2026-12-22)
方法: arXiv の HTML/抄録を読んだ(サブエージェント経由。PDFは Map the Flow が10MB超、他は復号不可)。「要約」は本文でなく要約由来で、引用前に再確認が要る。図表の値は読めていない。
- Look Then Write(2612.20531, AAAI-27, v1): 全て2候補(TVBench Action Sequence、TempCompass Event Order)。指標は log p の差(margin)。ヘッド単位(QK/OV)のパッチングと α·d_h の加算。精度は InternVL3.5 で書込ヘッドを1.5倍した1か所のみ(TVBench 67.87→69.42、ランダム 67.41; TempCompass 84.52→85.13)、検定なし。ステアリングの精度は未報告。択数別の報告なし。限界欄:「より大きな精度向上は未解決」。
- Before It Fades(2610.01595): 層単位(最終トークン、L_src 以降)。TempCompass/TVBench/AoTBench/MVBench。TVBench 平均(表1、原文): Qwen2.5-VL-7B 44.6→46.6、Qwen3-VL-8B 49.9→52.6、InternVL2.5-8B 57.2→58.3。択数・偶然水準・選択肢順の入れ替え平均は本文で見つからず。択数別の報告なし(課題別のみ)。McNemar(要約)。
- Map the Flow(2510.13251, ICLR 2026): 注意の遮断のみ(加算・ステアリングなし)。TVBench 5課題(表の例で AA/AS/ST=2択、MD/OC=4択と読めるが本文に明記なし)。TOMATO は keep-pathway(表3)のみ。LLaVA-NeXT-7B-Video-FT: Full TVBench 51.5 / TOMATO 30.2、Effective(42%の辺)51.2 / 29.2、Random 40.1 / 23.1。択数別の報告なし。
結論(確認できた範囲): ヘッド単位の加算介入で択数が確認できるのは2択のみ(Look Then Write)。多択のヘッド介入を択数別に報告した先行は見つけていない(網羅検索はしていない)。
