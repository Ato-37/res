# Logit Lens on the frozen top-10 q2l heads: keyword-list check and plan (2026-12-10, Claude)
Status: PLAN ONLY. No script written, nothing queued as a runnable job, no GPU run. Reason: see "Verdict".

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
