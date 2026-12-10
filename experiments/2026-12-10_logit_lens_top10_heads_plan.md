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
