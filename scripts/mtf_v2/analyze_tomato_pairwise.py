"""Preregistered analysis of experiments/2026-12-23_tomato_pairwise_plan.md. Run ONLY after the run has finished.
Primary: G30 - A, 2-option accuracy (mean of 2 orders), pooled over the 570 questions, unit = base-id cluster; bootstrap 95% + cluster sign-flip; delta = 2 pt.
Usage: analyze_tomato_pairwise.py --jsonl run.jsonl --meta cohort_meta.json --out results/tomato_pairwise_summary_YYYYMMDD.json"""
import argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--jsonl', required=True); ap.add_argument('--meta', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--expect', type=int, default=570); ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261223); ap.add_argument('--delta', type=float, default=2.0)
a = ap.parse_args()
meta = {(m['task'], m['ordinal']): m for m in json.load(open(a.meta))}
R = [json.loads(l) for l in open(a.jsonl)]; R = [d for d in R if 'meta' not in d]
keys = [(d['task'], d['video']) for d in R]; assert len(set(keys)) == len(keys), 'duplicates'
if len(R) != a.expect: raise SystemExit(f'STOP: {len(R)} != {a.expect}')
assert all(len(d['orders']) == 2 and all(o['n_options'] == 2 for o in d['orders']) for d in R)
acc = lambda d, c: float(np.mean([o[c]['pred'] == o['gold'] for o in d['orders']]))
rows = [dict(task=d['task'], n=meta[(d['task'], d['video'])]['n_options'], cl=meta[(d['task'], d['video'])]['cluster'], A=acc(d, 'base'), X=acc(d, 'G30'), D=acc(d, 'X_dir'),
             up=sum(o['base']['pred'] != o['gold'] and o['G30']['pred'] == o['gold'] for o in d['orders']), dn=sum(o['base']['pred'] == o['gold'] and o['G30']['pred'] != o['gold'] for o in d['orders']),
             ch=float(np.mean([o['base']['pred'] != o['G30']['pred'] for o in d['orders']]))) for d in R]
rng = np.random.default_rng(a.seed)
def stat(rs, f):
    cl = sorted({r['cl'] for r in rs}); ci = {c: i for i, c in enumerate(cl)}; s = np.zeros(len(cl)); c = np.zeros(len(cl))
    for r in rs: s[ci[r['cl']]] += f(r) * 100; c[ci[r['cl']]] += 1
    k = len(cl); e = s.sum() / c.sum()
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, k, k)) for _ in range(a.boot)]); ci95 = np.percentile(bs, [2.5, 97.5])
    sf = np.array([abs((s * rng.choice([-1, 1], k)).sum() / c.sum()) for _ in range(a.boot)]); p = (1 + (sf >= abs(e) - 1e-12).sum()) / (a.boot + 1)
    return dict(est=float(e), ci95=[float(ci95[0]), float(ci95[1])], p_signflip=float(p), n_questions=len(rs), n_clusters=k)
out = {'n_questions': len(rows), 'chance': 50.0, 'delta': a.delta}
for grp, sel in [('pooled', lambda r: True), ('Direction', lambda r: r['task'] == 'Direction'), ('ShapeTrend', lambda r: r['task'] == 'ShapeTrend'), ('n5', lambda r: r['n'] == 5), ('n6', lambda r: r['n'] == 6)]:
    rs = [r for r in rows if sel(r)]
    out[grp] = {'A': float(100 * np.mean([r['A'] for r in rs])), 'G30': float(100 * np.mean([r['X'] for r in rs])), 'X_dir': float(100 * np.mean([r['D'] for r in rs])),
                'G30-A': stat(rs, lambda r: r['X'] - r['A']), 'Xdir-A': stat(rs, lambda r: r['D'] - r['A']), 'up': sum(r['up'] for r in rs), 'down': sum(r['dn'] for r in rs), 'changed_pct': float(100 * np.mean([r['ch'] for r in rs]))}
lo, hi = out['pooled']['G30-A']['ci95']
out['reading'] = 'option count drives the effect (recovers in 2-option)' if lo > a.delta else ('does not recover in 2-option' if (lo > -a.delta and hi < a.delta) else 'undetermined')
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1)
for k in ['pooled', 'Direction', 'ShapeTrend', 'n5', 'n6']:
    g = out[k]; print(f"{k:10s} A={g['A']:.1f} G30={g['G30']:.1f} G30-A={g['G30-A']['est']:+.2f} [{g['G30-A']['ci95'][0]:+.2f},{g['G30-A']['ci95'][1]:+.2f}] p={g['G30-A']['p_signflip']:.4f} Xdir-A={g['Xdir-A']['est']:+.2f} up/down={g['up']}/{g['down']} chg={g['changed_pct']:.1f}%")
print('reading:', out['reading'])
