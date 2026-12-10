# AA head re-ranking, stage 2 (156 videos x 40 candidates)

Protocol: `2026-12-10_aa_full_selection_protocol.md`. Output `results/aa_stage2_ranking_20261210.json` (`scripts/mtf_v2/analyze_aa_stage2_20261210.py`); 6240/6240 values.

- AA10' = 20-28, 19-4, 18-30, 18-10, 20-10, 17-13, 18-9, 15-5, 16-30, 17-11 (0-based). 9 of 10 shared with the frozen AA10; 16-3 falls to rank 16 and 17-11 enters.
- Split-half (1000 splits of 78/78): rank correlation 0.87, top-10 overlap 8.4/10 on average.
- Scores: top three 0.21 / 0.19 / 0.13; ranks 6-10 are close (0.037 to 0.028).
- Limits: candidates are the stage-1 top 40, so the split-half and overlap values are within that preselected set; single-head restoration only; AA10' has not been evaluated on any task.
- Pending: greedy (stage 3), then the paired AA10' vs AA10 evaluation fixed in the protocol.
