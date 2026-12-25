"""Preregistered analysis of experiments/2026-12-25_head_necessity_plan.md. Run ONLY after the run has finished.
Primary: D = acc(mean of G30-R5_k, k=0..4) - acc(G30-T5), unit = video, bootstrap 95% CI, delta 2 pt (lo>+2: T5 needed; within +-2: same as random; else undetermined).
Secondary (exploratory, no multiplicity correction): contrasts vs base/G30 for every other condition."""
import argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True); ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261226); ap.add_argument('--expect', type=int, default=613)
a = ap.parse_args(); rng = np.random.default_rng(a.seed)
R = [json.loads(l) for l in open(a.run)][1:]
if len(R) != a.expect: raise SystemExit(f'STOP: {len(R)} != {a.expect}')
conds = [k for k, v in R[0]['orders'][0].items() if isinstance(v, dict)]
acc = {c: np.array([np.mean([o[c]['pred'] == o['gold'] for o in r['orders']]) * 100 for r in R]) for c in conds}
acc['G30-R5'] = np.mean([acc[f'G30-R5_{k}'] for k in range(5)], 0); acc['G30-R2'] = np.mean([acc[f'G30-R2_{k}'] for k in range(5)], 0)
def stat(x):
    n = len(x); bs = np.array([x[rng.integers(0, n, n)].mean() for _ in range(a.boot)]); return dict(est=float(x.mean()), ci95=[float(v) for v in np.percentile(bs, [2.5, 97.5])])
out = {'n': len(R), 'acc': {c: float(v.mean()) for c, v in acc.items()}, 'primary_D': stat(acc['G30-R5'] - acc['G30-T5'])}
out['secondary'] = {f'{c}-base': stat(acc[c] - acc['base']) for c in ['G30', 'G30-T2', 'G30-T5', 'T2', 'T5', 'G30-L17_20', 'L17_20only', 'G30-R5', 'G30-R2']}
out['secondary'].update({'G30-(G30-T2)': stat(acc['G30'] - acc['G30-T2']), 'G30-(G30-T5)': stat(acc['G30'] - acc['G30-T5']), 'G30-R2 minus G30-T2': stat(acc['G30-R2'] - acc['G30-T2']),
                         'G30-(G30-L17_20)': stat(acc['G30'] - acc['G30-L17_20']), 'G30-(L17_20only)': stat(acc['G30'] - acc['L17_20only'])})
lo, hi = out['primary_D']['ci95']; out['reading'] = 'T5 needed (D>+2pt)' if lo > 2 else ('same as random removal (within +-2pt)' if lo > -2 and hi < 2 else 'undetermined')
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1)
f = lambda s: f"{s['est']:+.2f} [{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]"
print('acc:', {c: round(v, 1) for c, v in out['acc'].items() if '_' not in c or c in ('G30-L17_20', 'L17_20only')}); print('primary D =', f(out['primary_D']), '->', out['reading'])
for k, s in out['secondary'].items(): print(f'  {k:22s} {f(s)}')
