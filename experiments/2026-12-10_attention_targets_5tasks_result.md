# Attention targets of the 10 q2l heads on five tasks (result)

Plan: `2026-12-10_attention_targets_5tasks_plan.md`. Run 2026-12-10 21:04-21:52 JST, 147/147 videos on each of 5 tasks, no failures. LLaVA-NeXT-7B-Video-FT, fp32 readout, RTX 5070 Ti.
Summary file: `results/mtf_attention_targets_5tasks_20261210.json` (`scripts/mtf_v2/analyze_attn5_20261210.py`; cohorts asserted equal to the figure cohorts).

| task | options | option text % (10 heads) | option text % (other heads, same layers) | stem % | video % | option tokens | agreement: all blocked -> 10 restored % | share of lost answers recovered % (post hoc) |
|---|---|---|---|---|---|---|---|---|
| Action Antonym | 2 | 40.8 | 6.8 | 10.8 | 7.1 | 12.2 | 56 -> 93 | 84 |\n| Scene Transition | 2 | 32.9 | 8.1 | 13.0 | 2.2 | 20.0 | 76 -> 90 | 60 |\n| Action Sequence | 2 | 34.4 | 6.2 | 11.6 | 6.5 | 13.6 | 57 -> 95 | 89 |\n| Moving Direction | 4 | 39.5 | 8.1 | 17.7 | 10.2 | 25.0 | 20 -> 73 | 67 |\n| Object Count | 4 | 11.8 | 3.7 | 11.3 | 7.5 | 9.0 | 41 -> 86 | 77 |

## Observations
- Moving Direction: the 10 heads attend to option text about as much as on Action Antonym, although restoration ends lower.
- Object Count: option share is much lower than elsewhere, yet restoration reaches 86%. Across these five tasks the option share does not track the restored level.
- Head 16-3 attends mainly to the question stem on all five tasks (45-100%).
- Moving Direction split (exploratory): restored n=108 option 39.8% / stem 17.6%; not restored n=39 option 38.6% / stem 17.9%. No visible difference (no test run).

## Limits
- Attention shares are descriptive; they do not show what the heads transmit, and no interval or test was computed.
- Option count and token length differ by task, so shares are not directly comparable (per option token, Moving Direction is about half of Action Antonym).
- The sum over all option texts does not show which option is attended, e.g. whether it is the one the model answers.
- The recovered share was defined after seeing the results.

## Next (not run)
- If the Moving Direction gap is to be explained: leave-one-out selection on Moving Direction dev videos (does a different set of 10 restore more?), fixed in a plan first.
