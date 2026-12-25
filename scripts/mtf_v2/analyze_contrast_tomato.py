"""Preregistered analysis of experiments/2026-12-25_contrast_ceiling_tomato_plan.md. Run ONLY after the run has finished.
Primary: G30 - C2(alpha=1) 2-option accuracy (mean of 2 orders), 570 q, unit = video cluster, bootstrap 95% + cluster sign-flip, delta 2 pt.
Secondary: C2-A, C1-A, G30-A, per task, post-hoc d-sign strata (d = m_base - m_rev from the dispersion run; uses gold label)."""
import argparse, json, numpy as np
O = '/home/ato121/external/mtf_v2/outputs/'
ap = argparse.ArgumentParser(); ap.add_argument('--new', default=O + 'contrast_tomato_20261225/run.jsonl'); ap.add_argument('--old', default=O + 'tomato_pairwise_20261223/run.jsonl')
ap.add_argument('--meta', default=O + 'tomato_pairwise_20261223/cohort_meta.json'); ap.add_argument('--disp', default=O + 'dispersion_tomato_20261223/run.jsonl')
ap.add_argument('--out', required=True); ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261225); ap.add_argument('--expect', type=int, default=570)
a = ap.parse_args(); rng = np.random.default_rng(a.seed)
meta = {(m['task'], m['ordinal']): m['cluster'] for m in json.load(open(a.meta))}
ld = lambda p: {(d['task'], d['video']): d for d in map(json.loads, open(p)) if 'meta' not in d}
N, Old, D = ld(a.new), ld(a.old), ld(a.disp)
if len(N) != a.expect or set(N) != set(Old) or set(N) != set(D): raise SystemExit(f'STOP: {len(N)} {len(Old)} {len(D)}')
sc = lambda o, al: int(np.argmax(np.array(o['lp_orig']) + al * (np.array(o['lp_orig']) - np.array(o['lp_rev']))))
rows = []
for k, d in N.items():
    ob = Old[k]['orders']; assert all(x['gold'] == y['gold'] for x, y in zip(d['orders'], ob))
    f = lambda fn: float(np.mean([fn(x, y) == x['gold'] for x, y in zip(d['orders'], ob)]))
    rows.append(dict(task=k[0], cl=meta[k], A=f(lambda x, y: y['base']['pred']), G=f(lambda x, y: y['G30']['pred']), C2=f(lambda x, y: sc(x, 1.0)), C1=f(lambda x, y: sc(x, 1e9)),
                     C05=f(lambda x, y: sc(x, .5)), C2x=f(lambda x, y: sc(x, 2.0)), dd=D[k]['m_base'] - D[k]['m_rev']))
def stat(rs, fn):
    cl = sorted({r['cl'] for r in rs}); ci = {c: i for i, c in enumerate(cl)}; s = np.zeros(len(cl)); c = np.zeros(len(cl))
    for r in rs: s[ci[r['cl']]] += fn(r) * 100; c[ci[r['cl']]] += 1
    kk = len(cl); e = s.sum() / c.sum()
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, kk, kk)) for _ in range(a.boot)]); lo, hi = np.percentile(bs, [2.5, 97.5])
    sf = np.array([abs((s * rng.choice([-1, 1], kk)).sum() / c.sum()) for _ in range(a.boot)]); p = (1 + (sf >= abs(e) - 1e-12).sum()) / (a.boot + 1)
    return dict(est=float(e), ci95=[float(lo), float(hi)], p=float(p), n=len(rs))
out = {}
groups = [('pooled', lambda r: True), ('Direction', lambda r: r['task'] == 'Direction'), ('ShapeTrend', lambda r: r['task'] == 'ShapeTrend'), ('d>0 (post-hoc)', lambda r: r['dd'] > 0), ('d<=0 (post-hoc)', lambda r: r['dd'] <= 0), ('d>0.2 (post-hoc)', lambda r: r['dd'] > 0.2)]
for g, sel in groups:
    rs = [r for r in rows if sel(r)]
    out[g] = {'acc': {k: float(100 * np.mean([r[k] for r in rs])) for k in ['A', 'G', 'C2', 'C1', 'C05', 'C2x']},
              'G30-C2': stat(rs, lambda r: r['G'] - r['C2']), 'C2-A': stat(rs, lambda r: r['C2'] - r['A']), 'C1-A': stat(rs, lambda r: r['C1'] - r['A']), 'G30-A': stat(rs, lambda r: r['G'] - r['A'])}
lo, hi = out['pooled']['G30-C2']['ci95']
out['reading'] = 'head injection beats output-level contrast' if lo > 2 else ('output-level contrast better by >2pt' if hi < -2 else ('equivalent within +-2pt' if (lo > -2 and hi < 2) else 'undetermined'))
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1)
for g, _ in groups:
    x = out[g]; f = lambda k: f"{x[k]['est']:+.2f} [{x[k]['ci95'][0]:+.2f},{x[k]['ci95'][1]:+.2f}]"
    print(f"{g:17s} n={x['G30-A']['n']:3d} A={x['acc']['A']:.1f} G30={x['acc']['G']:.1f} C2={x['acc']['C2']:.1f} C1={x['acc']['C1']:.1f} | G30-C2={f('G30-C2')} | C2-A={f('C2-A')} C1-A={f('C1-A')} G30-A={f('G30-A')}")
print('reading:', out['reading'])
