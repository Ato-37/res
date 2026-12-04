#!/usr/bin/env python3
"""Analyse the order-swapped fixed-test q2l follow-up (plan: experiments/2026-12-04_order_swap_test_plan.md).

Reads stored JSONL only and writes aggregate numbers (no video IDs). Refuses incomplete or mismatched cohorts, so no
interim effect can be produced. Primary: q2l-AA swapped-order endpoint; secondary: q2l-ST; Holm over these two.
"""
import argparse, hashlib, json, pathlib
import numpy as np
from scipy import stats
from analyze_frozen_heldout import (read_jsonl, holm, video_boot_ci, summarize, validate_unique_ids,
                                    validate_cohort, validate_head_sets, FROZEN_SPLIT_SHA256, TEST_NAMES, DEFAULT_SPLIT)

COHORTS = [('q2l-AA', 'Action Antonym', 'q2l_AA_swap'), ('q2l-ST', 'Scene Transition', 'q2l_ST_swap')]
LM = [f'restore_lm{i}' for i in range(10)]


def load(paths, task, variant):
    rows, metas = [], []
    for p in paths:
        m, r = read_jsonl(p); metas.append(m); rows += r
    for m in metas:
        assert m['task'] == task and m['pair'] == 'q2l:Action Antonym' and m['readout'] == 'fp32_lm_head'
        assert m['split_sha256'] == FROZEN_SPLIT_SHA256 and m['rand_seed'] == 777
        assert m.get('variant', 'oo') == variant
        assert m['top'] == metas[0]['top'] and m['lm_sets'] == metas[0]['lm_sets']
    validate_head_sets(metas[0]['top'], metas[0]['lm_sets'])
    validate_unique_ids([r['video'] for r in rows], f'{task}:{variant}')
    return metas[0], {r['video']: r for r in rows}


def endpoint(r):
    return float(np.mean([abs(r['d'][k]) for k in LM]) - abs(r['d']['restore_top10']))


def by_baseline_position(rows):
    """Answer changes split by where the unblocked answer was listed (1st = A, 2nd = B). Descriptive."""
    out = {}
    for pos in (0, 1):
        sel, full, top, rand = 0, 0, 0, 0.0
        for r in rows:
            b = r['base_margin']; g = r['gold_index']
            if (g if b > 0 else 1 - g) != pos: continue
            sel += 1
            changed = lambda d: (b + d > 0) != (b > 0)
            full += changed(r['d']['full']); top += changed(r['d']['restore_top10'])
            rand += np.mean([changed(r['d'][k]) for k in LM])
        out['first' if pos == 0 else 'second'] = {'n_baseline': sel, 'changed_full_block': int(full),
                                                  'changed_top10_restore': int(top), 'changed_random_mean': float(rand)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--orig-dir', type=pathlib.Path, required=True); ap.add_argument('--swap-dir', type=pathlib.Path, required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    if a.out.exists(): raise SystemExit(f'exists {a.out}')
    split_raw = DEFAULT_SPLIT.read_bytes()
    assert hashlib.sha256(split_raw).hexdigest() == FROZEN_SPLIT_SHA256
    split = json.loads(split_raw)
    res, inputs = {}, {}
    for label, task, prefix in COHORTS:
        op = [a.orig_dir / n for n in TEST_NAMES[label]]; sp = sorted(a.swap_dir.glob(prefix + '*.jsonl'))
        mo, o = load(op, task, 'oo'); ms, s = load(sp, task, 'so')
        assert mo['top'] == ms['top'] and mo['lm_sets'] == ms['lm_sets']
        expected = split['tasks'][task]['test']
        validate_cohort(list(o), expected, label); validate_cohort(list(s), expected, label)
        for v in o: assert o[v]['gold_index'] == 1 - s[v]['gold_index'], 'swap did not move the gold option'
        ids = sorted(o)
        y_s = np.array([endpoint(s[v]) for v in ids]); y_o = np.array([endpoint(o[v]) for v in ids])
        t = stats.ttest_1samp(y_s, 0.0)
        res[label] = {
            'n_videos': len(ids),
            'swapped_order': {'mean_nat': float(y_s.mean()), 'bootstrap95': video_boot_ci(y_s), 'p_raw_two_sided': float(t.pvalue),
                              'videos_positive': int((y_s > 0).sum())},
            'original_order_mean_nat': float(y_o.mean()),
            'both_orders_average': {'mean_nat': float(((y_o + y_s) / 2).mean()), 'bootstrap95': video_boot_ci((y_o + y_s) / 2)},
            'swapped_over_original_ratio': float(y_s.mean() / y_o.mean()),
            'by_baseline_position': {'original': by_baseline_position([o[v] for v in ids]), 'swapped': by_baseline_position([s[v] for v in ids])},
            'swapped_order_detail': {k: summarize([s[v] for v in ids])[k] for k in
                                     ('correct_counts_gold_margin_positive', 'baseline_margin_sign_agreement_descriptive',
                                      'positive_control_whole_path_block_descriptive_only')},
            'second_position_chosen': {name: {cond: int(sum(((r['gold_index'] if r['base_margin'] + (0 if cond == 'none' else r['d'][cond]) > 0
                                                            else 1 - r['gold_index']) == 1) for r in rows.values()))
                                              for cond in ('none', 'full', 'restore_top10')} for name, rows in (('original', o), ('swapped', s))},
        }
        inputs[label] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in op + sp}
    adj = holm([res[l]['swapped_order']['p_raw_two_sided'] for l, *_ in COHORTS])
    for (l, *_), p in zip(COHORTS, adj):
        res[l]['swapped_order']['p_holm2'] = p
        res[l]['swapped_order']['replicated'] = bool(p < 0.05 and res[l]['swapped_order']['mean_nat'] > 0)
    a.out.write_text(json.dumps({'schema': 'order_swap_test_followup_v1', 'inputs_sha256': inputs, 'results': res}, indent=2) + '\n')
    print(a.out.read_text())


if __name__ == '__main__':
    main()
