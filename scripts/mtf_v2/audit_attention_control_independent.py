#!/usr/bin/env python3
"""Independent read-only recomputation for the 2026-12-05 attention-control audit."""
import argparse, glob, hashlib, json, pathlib, re
import numpy as np
from scipy import stats

parser = argparse.ArgumentParser()
parser.add_argument('--new_dir', type=pathlib.Path, required=True)
parser.add_argument('--old_dir', type=pathlib.Path, required=True)
parser.add_argument('--summary', type=pathlib.Path, required=True)
parser.add_argument('--out', type=pathlib.Path, required=True)
args = parser.parse_args()
NEW, OLD, SUMMARY = args.new_dir, args.old_dir, args.summary
OLD_NAMES = {
    'q2l_AA': ['q2l_AA.jsonl', 'q2l_AA_resume20261204.jsonl'],
    'q2l_ST': ['q2l_ST_resume20261204.jsonl'],
    'v2q_AA': ['v2q_AA_resume20261204.jsonl'],
    'v2q_ST': ['v2q_ST_resume20261204.jsonl'],
}

def records(path):
    lines = pathlib.Path(path).read_bytes().splitlines()
    objs = [json.loads(line) for line in lines]
    return objs[0]['meta'], objs[1:]

def boot_ci(x, reps=20000, seed=0):
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(reps)])
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]

def event(video):
    m = re.match(r'(S\d+)C\d+(P\d+R\d+A\d+)', video)
    if not m:
        raise ValueError('unexpected opaque video identifier format')
    return m.group(1) + m.group(2)

files = sorted(glob.glob(str(NEW / '*_attn*.jsonl')))
assert len(files) == 4
cell_data = []
for f in files:
    path = pathlib.Path(f)
    raw = path.read_bytes()
    _, rows = records(path)
    rows.sort(key=lambda r: r['video'])
    short = path.name.split('_attn')[0]
    x = np.array([abs(r['d']['restore_attn']) - abs(r['d']['restore_top10']) for r in rows], dtype=float)
    p = float(stats.ttest_1samp(x, 0).pvalue)
    changes = {k: int(sum((r['base_margin'] + r['d'][k] > 0) != (r['base_margin'] > 0) for r in rows))
               for k in ('full', 'restore_top10', 'restore_attn', 'block_attn')}
    old = {}
    for name in OLD_NAMES[short]:
        _, old_rows = records(OLD / name)
        for r in old_rows:
            if r['video'] in old:
                raise ValueError('duplicate old reference ID')
            old[r['video']] = r
    assert set(old) == {r['video'] for r in rows}
    parity = max(max(abs(r['base_margin'] - old[r['video']]['base_margin']),
                      abs(r['base_margin'] + r['d']['full'] - old[r['video']]['base_margin'] - old[r['video']]['d']['full']),
                      abs(r['base_margin'] + r['d']['restore_top10'] - old[r['video']]['base_margin'] - old[r['video']]['d']['restore_top10'])) for r in rows)
    random_minus_attention = float(np.mean([
        np.mean([abs(old[r['video']]['d'][f'restore_lm{i}']) for i in range(10)]) - abs(r['d']['restore_attn'])
        for r in rows]))
    item = {
        'cell': short.replace('_', '-'), 'n': len(rows), 'raw_sha256': hashlib.sha256(raw).hexdigest(),
        'contrast_mean_nat': float(x.mean()), 'bootstrap95': boot_ci(x), 'paired_t_p_raw': p,
        'answers_changed': changes,
        'max_parity_abs_error_nat': float(parity),
        'descriptive_random_minus_attention_nat': random_minus_attention,
        'summary_hash_matches': False,
    }
    if short.endswith('_AA'):
        groups = {}
        for row, value in zip(rows, x):
            groups.setdefault(event(row['video']), []).append(float(value))
        g = list(groups.values())
        rng = np.random.default_rng(0)
        boots = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(10000)]
        item['performance_cluster_sensitivity'] = {
            'performances': len(g), 'bootstrap95': [float(v) for v in np.percentile(boots, [2.5, 97.5])],
            'performance_mean_t_p_unadjusted': float(stats.ttest_1samp([np.mean(z) for z in g], 0).pvalue),
        }
    cell_data.append(item)
# Holm step-down, preserving the original cell order.
ps = [c['paired_t_p_raw'] for c in cell_data]
order = np.argsort(ps)
adj = np.empty(len(ps)); running = 0.0
for rank, idx in enumerate(order):
    running = max(running, (len(ps) - rank) * ps[idx])
    adj[idx] = min(1.0, running)
for c, value in zip(cell_data, adj): c['holm4_p'] = float(value)
# Compare recomputed values to analyzer summary only after raw recomputation.
summary = json.loads(SUMMARY.read_text())
for c in cell_data:
    s = summary['cells'][c['cell']]
    checks = {
        'n': c['n'] == s['n'],
        'sha': c['raw_sha256'] == s['files'][0]['sha256'],
        'mean': c['contrast_mean_nat'] == s['contrast_attn_minus_top10_nat'],
        'ci': c['bootstrap95'] == s['bootstrap95'],
        'p': c['paired_t_p_raw'] == s['paired_t_p_raw'],
        'holm': c['holm4_p'] == s['holm4_p'],
        'changes': c['answers_changed'] == s['answers_changed'],
        'parity': c['max_parity_abs_error_nat'] == s['max_parity_abs_error_nat'],
        'random': c['descriptive_random_minus_attention_nat'] == s['descriptive_random_minus_attn_nat'],
    }
    if 'performance_cluster_sensitivity' in c:
        a, b = c['performance_cluster_sensitivity'], s['performance_cluster_sensitivity']
        checks['cluster'] = a['performances'] == b['performances'] and a['bootstrap95'] == b['bootstrap95'] and a['performance_mean_t_p_unadjusted'] == b['performance_mean_t_p_unadjusted']
    c['summary_hash_matches'] = all(checks.values())
    c['comparison_checks'] = checks
result = {
    'schema': 'mtf_attention_independent_audit_v1',
    'method': 'raw JSONL recomputation; video bootstrap 20000 seed 0; paired t; Holm across four cells; AA performance cluster bootstrap 10000 seed 0',
    'all_summary_comparisons_match': all(c['summary_hash_matches'] for c in cell_data),
    'cells': cell_data,
}
out = args.out
with out.open('x') as f:
    f.write(json.dumps(result, indent=2) + '\n')
print(out)
