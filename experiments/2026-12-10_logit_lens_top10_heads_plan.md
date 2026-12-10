# Logit Lens on the frozen top-10 q2l heads: keyword-list check and plan (2026-12-10, Claude)
Status: script written and QUEUED (2026-12-10 ~16:00, user request: after the ST dev99 / OC dev1-30 queue, before AA stage 2). Not run on GPU yet; GPU smoke happens inside the queue (2 videos, abort on failure without blocking later queues).

## Paper's method (official code ~/external/map-the-flow/analysis/logit_lens_analysis.py)
- Logit Lens on VIDEO-TOKEN hidden states per layer (not per head); share of top-1 tokens that fall in a keyword bag, per layer range.
- Keyword bags exist only for TVBench Action Sequence: spatial = objects (bag, bed, ..., table); "temporal" = 14 action verbs
  (eat close do down drink hold on open put sit throw tidy take up). The "temporal" label is the paper's; these are action words, not time words.
- Visualization part of the script builds the temporal vocabulary from the spatial dict (lines ~349, 365-366, apparent swap); the frequency plot (lines ~504-514) uses the correct dicts. Our earlier 7B reproduction (0.09 -> 0.35 %, 30 q) used the frequency part.

## Verdict on the list for our use: NOT adequate as is
1. Action-Sequence-specific: our evaluation tasks are Action Antonym / Scene Transition (+ AS, MD, OC); the list has no words for them.
2. Contains very frequent/ambiguous tokens (on, do, up, down, close): high base rate of top-1 hits unrelated to time -> need a base-rate control (same lens on shuffled-frame video or on random heads).
3. Words are actions (what), not order (before/after/first/then); it measures "action concepts in video tokens", not temporal order.
4. Our top-10 heads are q2l heads attending to option text (slide 16), so lens positions are mostly option tokens; keywords there reflect the option wording itself.

## Plan (to be frozen before any run)
- Step A (paper setting, sanity): official script, Action Sequence, paper list, 7B; already done once (direction only). Not repeated.
- Step B (new, exploratory, ours): per head (frozen AA10 vs 10 layer-matched random sets), take its top-attended positions (attention already extracted), apply lens to the residual at that layer, and to the head output through W_O (direct readout); report keyword share for (i) paper AS list on AS, (ii) per-task lists built from the task's own option/answer vocabulary FIXED BEFORE RUNNING; always with the base rate of the same tokens' own words and a random-heads comparison.
- Not claimed: a negative result = "not detected by this readout", not "no temporal information". Not explanation faithfulness.
- Needs: new script (does not exist), GPU smoke, then full. GPU queue is serial (extra: ST dev99 v2q -> OC dev1-30 -> aa stage2 -> aa greedy); this goes after greedy.

## Implemented (2026-12-10)
- `scripts/mtf_v2/flow_logit_lens_heads.py` (+ CPU test `test_flow_logit_lens_heads.py`: per-head contributions sum to o_proj output; passed). Direct readout of all 320 q2l heads (layers 15-24) at the answer-start position, one normal forward per video, no intervention.
  Score = (mean bag logit - mean vocab logit)/std vocab logit, two bags: fixed order-word list (before, after, first, then, next, finally, begin, beginning, start, end, previous, later, earlier, second, third, last, initially, afterwards, following, until; frozen in the script) and the video's own option content words (base-rate control).
  Evaluation cohort: AA test 134 + ST test 86 (descriptive; test was opened in earlier analyses). Comparison planned: frozen AA10 vs the other 310 heads (paired bootstrap over videos); top-20 decoded tokens of AA10 kept for description.
- Queue: `queues/queue_logit_lens_20261210.sh`, systemd `mtf-ll-dec10`; `queue_aa_stage2_20261210.sh` busy() now also waits for it (stage2 unit restarted, was still in its wait loop). Order: mtf-st-dec10b (ST dev99 v2q, OC dev1-30) -> mtf-ll-dec10 -> mtf-aa-stage2b -> mtf-aa-greedyb.
- Caveats: not the paper's video-token readout; word list is order words, not the paper's action verbs; untested on GPU (smoke in queue); the interpretation limits above apply.

## Result (2026-12-10 16:54, exploratory; queue smoke passed)
Cohort: AA test 134/134, ST test 86/86, no failures. Outputs ~/external/mtf_v2/outputs/logit_lens_20261210/test_*.jsonl (sha256 dcbb16f3..., b6514b95...); summary `results/logit_lens_20261210/summary.json` (`analyze_logit_lens_heads.py`).
| task | bag | AA10 mean | other 310 mean | diff [95% video bootstrap] | share of layer-matched random 10-sets >= AA10 |
|---|---|---:|---:|---|---:|
| AA | order words | 0.029 | 0.084 | -0.055 [-0.066,-0.044] | 0.66 |
| AA | option words | 0.168 | 0.191 | -0.023 [-0.046,0.000] | 0.50 |
| ST | order words | -0.003 | 0.086 | -0.089 [-0.100,-0.078] | 0.71 |
| ST | option words | 0.043 | 0.186 | -0.142 [-0.203,-0.079] | 0.81 |
- Order word in a head's top-1/5/20 (AA10 only, head-video pairs): AA 0/0/6 of 1340; ST 1/3/10 of 860 (mostly head 15,5 "second"/"before"/"first"). No other-head baseline for this count.
- Top tokens: several AA10 heads write answer letters (prompt ends "Best option:("). Head 16,3 writes topic words: AA "activity/actions/motion", ST "transition/sequence/progress/change"; these likely echo the question wording (not checked), post-hoc single-head observation.
- Interpretation: no sign in this readout that AA10 write order words more than comparable heads. Not evidence that temporal information is absent; the readout is not the paper's (video-token) lens; list chosen by us. The CI is over videos only; the layer-matched random-set share is the relevant "is AA10 unusual" figure. Layer/head indices 0-based.

## Follow-up (2026-12-10 17:0x): action-word bags (user request)
- From the first run's saved top-20 (AA10 only, no other-head baseline), pairs with a word in top-1/5/20: AA order 0/0/6, paper action words 0/0/1, general action words 119/127/135 (of 1340; 128 of the 135 are head 16,3); ST order 1/3/10, paper action 0/0/3, general action 7/23/64 (of 860).
- Queued second pass `mtf-ll2-dec10` (after mtf-st-dec10c, before AA stage2): same readout plus paper-action and general-action bags and best ranks for all 320 heads. The general-action list is post-hoc (chosen after seeing head 16,3).

## Second pass result (2026-12-10 17:52; AA test 134, ST test 86, no failures)
Share of (video, head) pairs with a bag word in the head's top-5 (%), AA10 vs other 310 heads: AA order 0.0 / 0.26, paper-action 0.0 / 0.78, option 0.0 / 1.39, general-action 9.4 / 1.94; ST order 0.23 / 0.93, paper-action 0.0 / 0.14, option 0.23 / 1.64, general-action 2.67 / 0.26.
Mean score (AA10 vs layer-matched random sets, share of sets >= AA10): order 0.66 (AA) / 0.71 (ST), paper-action 0.62 / 0.79, general-action 0.07 / 0.04.
- General-action excess is essentially head 16,3 alone (excluding it, top-5 share is 0.0% AA, 0.26% ST). The general-action list was chosen after seeing that head's tokens (post-hoc), so this is not confirmatory.
- Order words and the paper's action words: no excess in AA10. Summary `results/logit_lens_20261210/summary_pass2.json`.
