"""Preregistered analysis of experiments/2026-12-22_pairwise_tvbench_plan.md. Run ONLY after the run has finished.
Primary: G30 - A pooled over MD+OC (unit = video), 2-option accuracy (mean over the 2 orders), bootstrap 95% + sign-flip, delta = 2 pt.
Usage: analyze_pairwise_tvbench.py --jsonl run.jsonl --out results/pairwise_tvbench_summary_YYYYMMDD.json [--boot 20000] [--seed 20261223]"""
import argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--jsonl', required=True); ap.add_argument('--out', required=True); ap.add_argument('--expect', type=int, default=379)
ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261223); ap.add_argument('--delta', type=float, default=2.0)
a = ap.parse_args()
R = []
for l in open(a.jsonl):
    d = json.loads(l)
    if 'meta' in d: continue
    R.append(d)
keys = [(d['task'], d['video']) for d in R]
assert len(set(keys)) == len(keys), 'duplicates'
if len(R) != a.expect: raise SystemExit(f'STOP: {len(R)} != {a.expect} videos')
assert all(len(d['orders']) == 2 and all(o['n_options'] == 2 for o in d['orders']) for d in R)
acc = lambda d, c: float(np.mean([o[c]['pred'] == o['gold'] for o in d['orders']]))
conds = ['base', 'C', 'G30', 'RG30']; rng = np.random.default_rng(a.seed)
def stat(rs, f):
    v = np.array([f(d) for d in rs]) * 100; m = v.mean(); n = len(v)
    bs = np.array([v[rng.integers(0, n, n)].mean() for _ in range(a.boot)]); ci = np.percentile(bs, [2.5, 97.5])
    sf = np.array([abs((v * rng.choice([-1, 1], n)).mean()) for _ in range(a.boot)]); p = (1 + (sf >= abs(m) - 1e-12).sum()) / (a.boot + 1)
    return dict(est=float(m), ci95=[float(ci[0]), float(ci[1])], p_signflip=float(p), n=n)
out = {'n_videos': len(R), 'chance': 50.0, 'delta': a.delta}
for grp, sel in [('pooled', lambda d: True), ('Moving Direction', lambda d: d['task'] == 'Moving Direction'), ('Object Count', lambda d: d['task'] == 'Object Count')]:
    rs = [d for d in R if sel(d)]; g = {c: float(100 * np.mean([acc(d, c) for d in rs])) for c in conds}
    g['G30-A'] = stat(rs, lambda d: acc(d, 'G30') - acc(d, 'base')); g['C-A'] = stat(rs, lambda d: acc(d, 'C') - acc(d, 'base')); g['G30-RG30'] = stat(rs, lambda d: acc(d, 'G30') - acc(d, 'RG30'))
    for c in ['C', 'G30', 'RG30']:
        g['trans_' + c] = dict(up=int(sum((o['base']['pred'] != o['gold']) and (o[c]['pred'] == o['gold']) for d in rs for o in d['orders'])), down=int(sum((o['base']['pred'] == o['gold']) and (o[c]['pred'] != o['gold']) for d in rs for o in d['orders'])),
                               changed_pct=float(100 * np.mean([o['base']['pred'] != o[c]['pred'] for d in rs for o in d['orders']])))
    out[grp] = g
p = out['pooled']['G30-A']; lo, hi = p['ci95']
out['reading'] = 'format (option count) drives the effect' if lo > a.delta else ('not the format: effect below delta' if (lo > -a.delta and hi < a.delta) else 'undetermined')
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1)
for k in ['pooled', 'Moving Direction', 'Object Count']:
    g = out[k]; print(f"{k:17s} A={g['base']:.1f} C={g['C']:.1f} G30={g['G30']:.1f} RG30={g['RG30']:.1f}  G30-A={g['G30-A']['est']:+.2f} [{g['G30-A']['ci95'][0]:+.2f},{g['G30-A']['ci95'][1]:+.2f}] p={g['G30-A']['p_signflip']:.4f}  up/down G30={g['trans_G30']['up']}/{g['trans_G30']['down']}")
print('reading:', out['reading'])
