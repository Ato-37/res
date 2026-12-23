"""Preregistered analysis (experiments/2026-12-23_option_dispersion_plan.md, revision of 2026-12-23 18:40). Run ONLY after the run finished.
Primary (two correlations, unit = question, cluster bootstrap 95% CI over base-id clusters, Spearman):
 (a) actual_shift vs first_order (S);  (b) actual_shift vs d = m_base - m_rev (signed reversal sensitivity).
Secondary (descriptive): actual_shift vs dnorm/znorm and cos; by task and original n; mean actual_shift.
Usage: analyze_dispersion_tomato.py --jsonl run.jsonl --meta cohort_meta.json --out OUT.json"""
import argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--jsonl', required=True); ap.add_argument('--meta', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--expect', type=int, default=570); ap.add_argument('--boot', type=int, default=5000); ap.add_argument('--seed', type=int, default=20261223)
a = ap.parse_args()
meta = {(m['task'], m['ordinal']): m for m in json.load(open(a.meta))}
R = [json.loads(l) for l in open(a.jsonl)]; R = [d for d in R if 'meta' not in d]
keys = [(d['task'], d['video']) for d in R]; assert len(set(keys)) == len(keys)
if len(R) != a.expect: raise SystemExit(f'STOP: {len(R)} != {a.expect}')
for d in R:
    m = meta[(d['task'], d['video'])]; d['cl'] = m['cluster']; d['d'] = d['m_base'] - d['m_rev']; d['rel'] = d['dnorm'] / d['znorm']; d['absd'] = abs(d['d'])
def rank(x): 
    o = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[o] = np.arange(len(x)); 
    for v in np.unique(x):
        i = x == v
        if i.sum() > 1: r[i] = r[i].mean()
    return r
def sp(x, y):
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0: return float('nan')
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])
rng = np.random.default_rng(a.seed)
def corr(rs, fx, fy):
    x = np.array([fx(r) for r in rs]); y = np.array([fy(r) for r in rs]); est = sp(x, y)
    cl = sorted({r['cl'] for r in rs}); idx = {c: [i for i, r in enumerate(rs) if r['cl'] == c] for c in cl}; bs = []
    for _ in range(a.boot):
        ii = np.concatenate([idx[cl[j]] for j in rng.integers(0, len(cl), len(cl))]); bs.append(sp(x[ii], y[ii]))
    bs = np.array([b for b in bs if b == b]); return dict(rho=est, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=len(rs))
out = {'n_questions': len(R), 'mean_actual_shift': float(np.mean([r['actual_shift'] for r in R])), 'mean_first_order': float(np.mean([r['first_order'] for r in R]))}
out['primary_a_shift_vs_firstorder'] = corr(R, lambda r: r['first_order'], lambda r: r['actual_shift'])
out['primary_b_shift_vs_d'] = corr(R, lambda r: r['d'], lambda r: r['actual_shift'])
out['secondary'] = {'shift_vs_rel_dnorm': corr(R, lambda r: r['rel'], lambda r: r['actual_shift']), 'shift_vs_cos': corr(R, lambda r: r['cos'], lambda r: r['actual_shift']), 'shift_vs_absd': corr(R, lambda r: r['absd'], lambda r: r['actual_shift'])}
out['strata'] = {}
for name, sel in [('Direction', lambda r: r['task'] == 'Direction'), ('ShapeTrend', lambda r: r['task'] == 'ShapeTrend'), ('n5', lambda r: r['n_options'] == 5), ('n6', lambda r: r['n_options'] == 6)]:
    rs = [r for r in R if sel(r)]
    if len(rs) < 5: continue
    out['strata'][name] = dict(n=len(rs), mean_shift=float(np.mean([r['actual_shift'] for r in rs])), median_rel_dnorm=float(np.median([r['rel'] for r in rs])), median_cos=float(np.median([r['cos'] for r in rs])),
                              median_absd=float(np.median([r['absd'] for r in rs])), rho_shift_vs_d=corr(rs, lambda r: r['d'], lambda r: r['actual_shift'])['rho'], rho_shift_vs_firstorder=corr(rs, lambda r: r['first_order'], lambda r: r['actual_shift'])['rho'])
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1)
print(f"mean actual_shift {out['mean_actual_shift']:+.3f}  mean first_order {out['mean_first_order']:+.3f}")
for k in ['primary_a_shift_vs_firstorder', 'primary_b_shift_vs_d']: print(k, f"rho={out[k]['rho']:+.3f} [{out[k]['ci95'][0]:+.3f},{out[k]['ci95'][1]:+.3f}]")
for k, v in out['secondary'].items(): print(k, f"rho={v['rho']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]")
for k, v in out['strata'].items(): print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
