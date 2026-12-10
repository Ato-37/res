# Slide 16 updated to the pathway-regularization v3 result

- Source: branch `pathway-reg-tvbench` (commit fdaf97a), `experiments/2026-12-09_pathway_reg_v3_run_log.md`, `results/pathway_reg/v3_test_*`. The training and primary analysis were run on the lab server, not in this session.
- Slide numbers: `results/pathway_reg_v3_slide_numbers_20261210.json`, recomputed here from the seven test logs (579 videos each). Accuracies match `v3_test_analysis_20261210.txt` (54.0 / 61.2 / 60.0 / 61.1). The "shift under block" column on test (1.93 / 1.32 / 0.46 / 1.32) is a post hoc descriptive value computed for the slide, not part of the frozen analysis.
- Primary (from the run log): C1 - C2 = -1.12 points [-2.37, +0.13], equivalent within +-3. C0 - base = +7.2.
- Changed in deck 12SOfG: slide 16 text, table and speaker notes. Slide 17 not changed.
- Not yet available: blank-video check B (protocol committed, no result on the branch).

## Revision (same day, user: the score-difference metric is unreadable)
Slide 16 now shows "share of videos whose answer changes when q2l (layers 16-25) is blocked" (`results/pathway_reg_v3_answer_change_20261210.json`): base 49.1, no-block training 54.9, q2l-block training 30.1, early-layer-block training 53.7 (%). Same direction as the margin-shift values; post hoc, original option order, not part of the frozen analysis. Training method summary added to the speaker notes (from `configs/pathway_reg_v3.json` and `train_pathway_reg_v3.py` at fdaf97a).
