"""Preregistered analysis of experiments/2026-12-24_g10_tomato_pairwise_plan.md. Run ONLY after the run has finished.
Primary: G10 - A (2-option accuracy, mean of 2 orders, 570 q, unit = video cluster, bootstrap 95% + cluster sign-flip, delta 2 pt).
Secondary: G10 - G30 (same questions/pairs, from tomato_pairwise_20261223), A parity, up/down, post-hoc d-sign split (d = m_base - m_rev from dispersion run; uses gold label -> diagnostic)."""
import argparse, json, numpy as np
ap = argparse.ArgumentParser()
O = '/home/ato121/external/mtf_v2/outputs/'
ap.add_argument('--g10', default=O + 'tomato_pairwise_g10_20261224/run.jsonl'); ap.add_argument('--g30', default=O + 'tomato_pairwise_20261223/run.jsonl')
ap.add_argument('--meta', default=O + 'tomato_pairwise_20261223/cohort_meta.json'); ap.add_argument('--disp', default=O + 'dispersion_tomato_20261223/run.jsonl')
ap.add_argument('--out', required=True); ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261224); ap.add_argument('--delta', type=float, default=2.0)
a = ap.parse_args()
meta = {(m['task'], m['ordinal']): m for m in json.load(open(a.meta))}
ld = lambda p: {(d['task'], d['video']): d for d in map(json.loads, open(p)) if 'meta' not in d}
R, S, D = ld(a.g10), ld(a.g30), ld(a.disp)
assert len(R) == 570 and set(R) == set(S) == set(D), (len(R), len(S), len(D))
acc = lambda d, c: float(np.mean([o[c]['pred'] == o['gold'] for o in d['orders']]))
mism = sum(R[k]['orders'][i]['base']['pred'] != S[k]['orders'][i]['base']['pred'] for k in R for i in range(2))
rows = []
for k, d in R.items():
    o = d['orders']; rows.append(dict(task=k[0], cl=meta[k]['cluster'], A=acc(d, 'base'), X=acc(d, 'G10'), Y=acc(S[k], 'G30'), dd=D[k]['m_base'] - D[k]['m_rev'],
        up=sum(x['base']['pred'] != x['gold'] and x['G10']['pred'] == x['gold'] for x in o), dn=sum(x['base']['pred'] == x['gold'] and x['G10']['pred'] != x['gold'] for x in o)))
rng = np.random.default_rng(a.seed)
def stat(rs, f):
    cl = sorted({r['cl'] for r in rs}); ci = {c: i for i, c in enumerate(cl)}; s = np.zeros(len(cl)); c = np.zeros(len(cl))
    for r in rs: s[ci[r['cl']]] += f(r) * 100; c[ci[r['cl']]] += 1
    k = len(cl); e = s.sum() / c.sum()
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, k, k)) for _ in range(a.boot)]); lo, hi = np.percentile(bs, [2.5, 97.5])
    sf = np.array([abs((s * rng.choice([-1, 1], k)).sum() / c.sum()) for _ in range(a.boot)]); p = (1 + (sf >= abs(e) - 1e-12).sum()) / (a.boot + 1)
    return dict(est=float(e), ci95=[float(lo), float(hi)], p=float(p), n=len(rs), clusters=k)
out = {'A_parity_mismatch_orders_vs_G30run': int(mism), 'delta': a.delta}
groups = [('pooled', lambda r: True), ('Direction', lambda r: r['task'] == 'Direction'), ('ShapeTrend', lambda r: r['task'] == 'ShapeTrend'),
          ('d>0 (post-hoc)', lambda r: r['dd'] > 0), ('d<0 (post-hoc)', lambda r: r['dd'] <= 0), ('d>0.2 (post-hoc)', lambda r: r['dd'] > 0.2), ('d<-0.2 (post-hoc)', lambda r: r['dd'] < -0.2)]
for g, sel in groups:
    rs = [r for r in rows if sel(r)]
    if len(rs) < 5: continue
    out[g] = {'A': float(100 * np.mean([r['A'] for r in rs])), 'G10': float(100 * np.mean([r['X'] for r in rs])), 'G30': float(100 * np.mean([r['Y'] for r in rs])),
              'G10-A': stat(rs, lambda r: r['X'] - r['A']), 'G30-A': stat(rs, lambda r: r['Y'] - r['A']), 'G10-G30': stat(rs, lambda r: r['X'] - r['Y']), 'up': sum(r['up'] for r in rs), 'down': sum(r['dn'] for r in rs)}
lo, hi = out['pooled']['G10-A']['ci95']
out['reading'] = '10 heads suffice (lower bound > +delta)' if lo > a.delta else ('10 heads insufficient (within +-delta)' if (lo > -a.delta and hi < a.delta) else 'undetermined')
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1)
print('A parity mismatches (orders):', mism)
for g, _ in groups:
    if g in out:
        x = out[g]; f = lambda k: f"{x[k]['est']:+.2f} [{x[k]['ci95'][0]:+.2f},{x[k]['ci95'][1]:+.2f}]"
        print(f"{g:18s} n={x['G10-A']['n']:3d} A={x['A']:.1f} G10-A={f('G10-A')} p={x['G10-A']['p']:.4f} | G30-A={f('G30-A')} | G10-G30={f('G10-G30')} up/dn={x['up']}/{x['down']}")
print('reading:', out['reading'])
