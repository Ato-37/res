#!/usr/bin/env python3
"""Summarise run_video_token_drop.py output (aggregate only). Plan: experiments/2026-12-04_order_swap_test_plan.md section 2."""
import json, statistics as st, sys
from analyze_frozen_heldout import video_boot_ci

rows = [json.loads(l) for l in open(sys.argv[1])]
meta, body = rows[0]['meta'], [r for r in rows[1:] if 'conditions' in r]
failures = [r for r in rows[1:] if 'failure' in r]
med = lambda r, c, k='seconds': st.median(x[k] for x in r['conditions'][c])
out = {'n_requested': meta['n'], 'n_complete': len(body), 'failures': len(failures)}
if len(body) == meta['n'] and not failures:
    for c in ('noop', 'block_video_keys', 'drop_video'):
        d = [med(r, c) - med(r, 'standard') for r in body]
        out[f'{c}_minus_standard_seconds'] = {'mean': sum(d) / len(d), 'bootstrap95': video_boot_ci(d)}
    out['mean_of_median_seconds'] = {c: sum(med(r, c) for r in body) / len(body) for c in meta['conditions']}
    out['max_peak_allocated_mib'] = {c: max(med(r, c, 'peak_allocated_mib') for r in body) for c in meta['conditions']}
    p = [x for r in body for x in r['parity']]
    out['max_block_drop_margin_error'] = max(x['block_drop_margin_error'] for x in p)
    out['max_block_drop_full_vocab_logit_error'] = max(x['block_drop_max_abs_logit_error'] for x in p)
    same = lambda a, b: sum(r['conditions'][a][0]['answer_index'] == r['conditions'][b][0]['answer_index'] for r in body)
    out['same_answer'] = {'drop_vs_block': same('drop_video', 'block_video_keys'), 'drop_vs_standard': same('drop_video', 'standard')}
    out['correct'] = {c: sum(r['conditions'][c][0]['answer_index'] == r['gold_index'] for r in body) for c in meta['conditions']}
print(json.dumps(out, indent=2))
