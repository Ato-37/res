"""Post-hoc sensitivity of the frozen held-out Action Antonym results to NTU multi-camera overlap.

NTU names are SsssCcccPpppRrrrAaaa; files differing only in C are the same performance seen by another
camera. The v1 split hashes file names, so one performance can span selection, dev and test.
Usage: python scripts/mtf_v2/analyze_event_overlap.py --data_dir <heldout dir> [--out summary.json]
Cluster bootstrap resamples performances (10000 reps, seed 0). Exploratory; run after unblinding.
"""
import argparse, glob, hashlib, json, os, re
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--data_dir', required=True)
ap.add_argument('--split', default='scripts/mtf_v2/tvbench_split_v1.json')
ap.add_argument('--out', default='')
a = ap.parse_args()
cohort = json.load(open(a.split))['tasks']['Action Antonym']


def event(name):
    m = re.match(r'(S\d+)C\d+(P\d+R\d+A\d+)', name)
    return m.group(1) + m.group(2)


select = {event(v) for v in cohort['dev'][:30]}
dev = {event(v) for v in cohort['dev']}
out = {'split_sha256': hashlib.sha256(open(a.split, 'rb').read()).hexdigest(),
       'test_videos': len(cohort['test']), 'test_events': len({event(v) for v in cohort['test']}),
       'test_videos_sharing_event_with_select30': sum(event(v) in select for v in cohort['test']),
       'test_videos_sharing_event_with_any_dev': sum(event(v) in dev for v in cohort['test'])}
rng = np.random.default_rng(0)
for cond in ('q2l_AA', 'v2q_AA'):
    rows = {}
    for f in sorted(glob.glob(os.path.join(a.data_dir, cond + '*.jsonl'))):
        for line in open(f):
            r = json.loads(line)
            if 'video' in r:
                rows[r['video']] = r
    if set(rows) != set(cohort['test']):
        raise SystemExit(f'{cond}: cohort mismatch ({len(rows)} rows)')
    for name, keep in (('all', lambda v: True), ('excl_select30_events', lambda v: event(v) not in select),
                       ('excl_all_dev_events', lambda v: event(v) not in dev)):
        groups, values = {}, []
        for v, r in rows.items():
            if keep(v):
                d = r['d']
                x = np.mean([abs(d[f'restore_lm{i}']) for i in range(10)]) - abs(d['restore_top10'])
                values.append(x)
                groups.setdefault(event(v), []).append(x)
        g = list(groups.values())
        boot = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(10000)]
        out[f'{cond}:{name}'] = {'n': len(values), 'events': len(g), 'mean_nat': float(np.mean(values)),
                                 'cluster_boot95': [float(np.percentile(boot, q)) for q in (2.5, 97.5)],
                                 'event_mean_t_p_unadjusted': float(stats.ttest_1samp([np.mean(z) for z in g], 0).pvalue)}
print(json.dumps(out, indent=1))
if a.out:
    with open(a.out, 'x') as f:
        json.dump(out, f, indent=1)
