# 10 selected q2l heads: where do they attend on the other tasks? (plan, written before the run)

Requested by the user (2026-12-10): repeat the slide-15 attention measurement on the other tasks, especially Moving Direction, where restoring the 10 heads works less well (73%).

- Runner: `scripts/mtf_v2/flow_head_char.py --mode attn` (same as the Action Antonym 156-video run), no knockout, frozen AA top-10.
- Videos: exactly the 147 per task behind the equal-N figures (`scripts/mtf_v2/attn_cohorts_20261210/`, verified against the figure manifest). Action Antonym is re-measured on its 147 so all five tasks are comparable.
- Fixed descriptive quantities (last-position attention, per head and averaged over the 10): share to all option texts, to the question stem, to option letters, to video frames; the same for the other heads of the same layers.
- Comparison caveat: option count and token length differ by task, so also report the option share per option token and the ratio to the other heads of the same layers.
- Moving Direction only, exploratory: compare videos where restore-top10 agrees with the normal answer vs not.
- Limits: attention targets are correlational; they do not show why restoration is weaker. No new head selection from these results.
- GPU: the greedy queue (resumable) is stopped for this run and restarted afterwards.
