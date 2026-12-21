"""Stage 3 (TOMATO) analysis, exactly as preregistered in experiments/2026-12-21_stage3_tomato_prereg.md.
Usage: analyze_stage3_tomato.py --jsonl tomato.jsonl --meta cohort_meta.json --out results/stage3_tomato_summary_YYYYMMDD.json [--boot 20000] [--seed 20261222]
Run ONLY after the run has finished (no interim analysis). Unit = base-id cluster. Primary: X-A pooled accuracy
(per-question accuracy = mean over all option orders), cluster bootstrap 95% + cluster sign-flip, equivalence (-2,+2) pt.
"""
import argparse, json, collections
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--jsonl', required=True); ap.add_argument('--meta', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261222)
ap.add_argument('--X', default='G30'); ap.add_argument('--ctrl', default='X_dir'); ap.add_argument('--delta', type=float, default=2.0)
a = ap.parse_args()

meta = json.load(open(a.meta))
idx = {(m['task'], m['ordinal']): i for i, m in enumerate(meta)}
assert len(idx) == len(meta), 'duplicate (task, ordinal) in meta'
recs = {}
dups = 0; failed = []
for l in open(a.jsonl):
    l = l.strip()
    if not l: continue
    d = json.loads(l)
    if 'meta' in d: continue
    k = (d['task'], d['video'])
    if 'error' in d or 'orders' not in d or not d['orders']:
        failed.append(k); continue
    if k in recs: dups += 1
    recs[k] = d
N_req = len(meta)
eff = [k for k in idx if k in recs]
missing = [k for k in idx if k not in recs and k not in failed]
report = {'requested': N_req, 'effective': len(eff), 'duplicates': dups, 'failed': len(failed), 'missing': len(missing)}
assert dups == 0, 'duplicate records'
excl = (N_req - len(eff)) / N_req
report['excluded_fraction'] = excl
if missing or excl > 0.02:
    report['status'] = 'STOP: incomplete or exclusions >2%'; json.dump(report, open(a.out, 'w'), ensure_ascii=False, indent=1); print(report); raise SystemExit(1)

q = []  # per-question arrays
for k in eff:
    r = recs[k]; m = meta[idx[k]]
    O = r['orders']
    acc = lambda c: float(np.mean([o[c]['pred'] == o['gold'] for o in O]))
    row = dict(task=k[0], cluster=m['cluster'], n=m['n_options'], null=bool(m.get('null_control')),
               A=acc('base'), X=acc(a.X), chance=1.0 / m['n_options'],
               changed=float(np.mean([o[a.X]['pred'] != o['base']['pred'] for o in O])),
               up=sum((o['base']['pred'] != o['gold']) and (o[a.X]['pred'] == o['gold']) for o in O),
               down=sum((o['base']['pred'] == o['gold']) and (o[a.X]['pred'] != o['gold']) for o in O), orders=len(O))
    row['C'] = acc(a.ctrl) if (m.get('null_control') and a.ctrl in O[0]) else None
    q.append(row)
report['n_orders'] = int(sum(r['orders'] for r in q))
cl = sorted({r['cluster'] for r in q}); ci = {c: i for i, c in enumerate(cl)}
cid = np.array([ci[r['cluster']] for r in q]); nC = len(cl)
rng = np.random.default_rng(a.seed)

def stat(vals, mask=None):
    """pooled mean (x100) with cluster bootstrap CI and cluster sign-flip p; vals = per-question values (diff or acc)."""
    v = np.array(vals, float); m = np.ones(len(v), bool) if mask is None else np.array(mask, bool)
    v = v * m; cnt = m.astype(float)
    s = np.bincount(cid, v, nC); n = np.bincount(cid, cnt, nC)
    est = 100 * s.sum() / n.sum()
    bs = np.empty(a.boot)
    for b in range(a.boot):
        w = rng.integers(0, nC, nC)
        bs[b] = 100 * s[w].sum() / max(n[w].sum(), 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    sg = rng.choice([-1.0, 1.0], size=(a.boot, nC))
    perm = 100 * (sg @ s) / n.sum()
    p = (1 + np.sum(np.abs(perm) >= abs(est) - 1e-12)) / (a.boot + 1)
    return dict(est=float(est), ci95=[float(lo), float(hi)], p_signflip=float(p), n_questions=int(n.sum()), n_clusters=int((n > 0).sum()))

A = np.array([r['A'] for r in q]); X = np.array([r['X'] for r in q]); ch = np.array([r['chance'] for r in q])
res = {'meta': report}
res['accuracy_A'] = stat(A); res['accuracy_X'] = stat(X)
res['chance_mean_pct'] = float(100 * ch.mean())
res['primary_X_minus_A'] = stat(X - A)
pr = res['primary_X_minus_A']
res['primary_X_minus_A']['equivalent_within_delta'] = bool(pr['ci95'][0] > -a.delta and pr['ci95'][1] < a.delta)
res['primary_X_minus_A']['ci_excludes_zero_positive'] = bool(pr['ci95'][0] > 0)
res['check_baseline_above_chance'] = bool(res['accuracy_A']['ci95'][0] > res['chance_mean_pct'])
res['changed_pct'] = float(100 * np.mean([r['changed'] for r in q]))
res['check_changed_ge_5pct'] = bool(res['changed_pct'] >= 5.0)
nm = np.array([r['null'] for r in q])
if nm.any():
    Cc = np.array([r['C'] if r['C'] is not None else 0.0 for r in q])
    nc = stat(Cc - A, nm); nc['within_delta'] = bool(nc['ci95'][0] > -a.delta and nc['ci95'][1] < a.delta); res['null_control_Xdir_minus_A'] = nc
res['orders_up_down'] = {'wrong_to_right': int(sum(r['up'] for r in q)), 'right_to_wrong': int(sum(r['down'] for r in q))}
res['by_task'] = {t: stat(X - A, [r['task'] == t for r in q]) for t in sorted({r['task'] for r in q})}
res['by_n_options'] = {str(n): stat(X - A, [r['n'] == n for r in q]) for n in sorted({r['n'] for r in q})}
res['by_task_baseline'] = {t: float(100 * np.mean([r['A'] for r in q if r['task'] == t])) for t in res['by_task']}
json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ['meta', 'primary_X_minus_A', 'accuracy_A', 'chance_mean_pct', 'changed_pct']}, ensure_ascii=False, indent=1))
