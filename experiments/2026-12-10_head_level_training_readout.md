# Head-level blocking during training: answer-change readout from the v2 run (post hoc)

Source: `pathway-reg-tvbench` fdaf97a, `results/pathway_reg/test_{base,C0..C4}_20261208/log.jsonl` (220 test videos, Action Antonym + Scene Transition, 1 seed, no option-order balancing). C3 = train with the 10 AA heads blocked, C4 = 10 layer-matched random heads.

| model | answer changes when the 10 heads are blocked at test % | accuracy % (no block) |
|---|---:|---:|
| base | 33.2 | 61.4 |
| trained, no block (C0) | 40.9 | 71.4 |
| trained, 10 heads blocked (C3) | 19.5 | 72.7 |
| trained, random 10 blocked (C4) | 40.0 | 71.4 |

Blocking the matched random heads at test changes 0.0-0.9% of answers. C3 - C4 accuracy +1.4 points [-2.7, +5.5] (frozen analysis), not detected. The change rates are computed after the fact. Deck not changed.

Update (same day): the user chose to show this table on slide 16 (deck 12SOfG); notes rewritten, with the v3 layer-level result kept as an expected question. Open point raised by the user: a head-level condition was not run at v3 scale (5 tasks, order balancing, seeds); not planned or run yet.
