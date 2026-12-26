"""Frozen-rule analysis (experiments/2026-12-26_multiview_frozen_rule.md). 2-option, 2 option orders, content-level order ensemble. Views: rev (lp_rev), shuf mean(3), half. RSH = mean of the three contrasts (lp_orig - view).
Primary: C2-ens(RSH, alpha=1) - C2-ens(R, alpha=1), delta 1pt. Secondary: C2-ens(S) - base-ens, C2-ens(RSH) - base-ens. --dataset tvbench is a sanity reproduction (exploratory); tomato is the one-shot validation."""
import argparse, json, numpy as np
O = '/home/ato121/external/mtf_v2/outputs/'; ld = lambda p: [json.loads(l) for l in open(O + p)][1:]
ap = argparse.ArgumentParser(); ap.add_argument('--dataset', choices=['tvbench', 'tomato'], required=True); ap.add_argument('--out', required=True); ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261226); a = ap.parse_args(); rng = np.random.default_rng(a.seed)
if a.dataset == 'tvbench': A, B = ld('contrast_ceiling_20261224/tvb613.jsonl'), ld('multiview_tvb_20261226/run.jsonl'); meta = None; expect = 613
else:
    A, B = ld('contrast_tomato_20261225/run.jsonl'), ld('multiview_tomato_20261226/run.jsonl'); expect = 570
    meta = {(m['task'], m['ordinal']): m['cluster'] for m in json.load(open(O + 'tomato_pairwise_20261223/cohort_meta.json'))}
Ad = {(r['task'], r['video']): r for r in A}; Bd = {(r['task'], r['video']): r for r in B}
if not (set(Ad) == set(Bd) and len(Ad) == expect): raise SystemExit(f'STOP {len(Ad)} {len(Bd)}')
am = lambda x: int(np.argmax(x)); Q = []
for k, x in Ad.items():
    b = Bd[k]; o = x['orders']; assert o[0]['n_options'] == 2 and o[1]['gold'] == 1 - o[0]['gold']; d = dict(g=o[0]['gold'], cl=(meta[k] if meta else k))
    for nm, src in [('orig', 'lp_orig'), ('rev', 'lp_rev')]: d[nm] = [np.array(o[0][src]), np.array(o[1][src])[::-1]]
    for j in range(3): d[f's{j}'] = [np.array(b['orders'][0][f'lp_shuf{j}']), np.array(b['orders'][1][f'lp_shuf{j}'])[::-1]]
    d['half'] = [np.array(b['orders'][0]['lp_half']), np.array(b['orders'][1]['lp_half'])[::-1]]; Q.append(d)
def con(q, k, kind):
    cR = q['orig'][k] - q['rev'][k]; cS = q['orig'][k] - np.mean([q[f's{j}'][k] for j in range(3)], 0); cH = q['orig'][k] - q['half'][k]
    return {'R': cR, 'S': cS, 'RSH': (cR + cS + cH) / 3}[kind]
ens = lambda q, kind, al=1.0: am(sum(q['orig'][k] + al * con(q, k, kind) for k in (0, 1)))
V = {'base_ens': [am(q['orig'][0] + q['orig'][1]) == q['g'] for q in Q], 'C2ens_R': [ens(q, 'R') == q['g'] for q in Q], 'C2ens_S': [ens(q, 'S') == q['g'] for q in Q], 'C2ens_RSH': [ens(q, 'RSH') == q['g'] for q in Q],
     'C1ens_RSH(ref)': [am(sum(con(q, k, 'RSH') for k in (0, 1))) == q['g'] for q in Q]}
V = {k: np.array(v, float) * 100 for k, v in V.items()}; cl = sorted({q['cl'] for q in Q}, key=str); ci = {c: i for i, c in enumerate(cl)}; idx = np.array([ci[q['cl']] for q in Q])
def stat(x):
    s = np.bincount(idx, x, len(cl)); c = np.bincount(idx, minlength=len(cl)); bs = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(cl), len(cl)) for _ in range(a.boot))]
    return dict(est=float(x.mean()), ci95=[float(v) for v in np.percentile(bs, [2.5, 97.5])])
out = {'dataset': a.dataset, 'n': len(Q), 'acc': {k: float(v.mean()) for k, v in V.items()}, 'primary_RSH_minus_R': stat(V['C2ens_RSH'] - V['C2ens_R']), 'S_minus_baseens': stat(V['C2ens_S'] - V['base_ens']),
       'RSH_minus_baseens': stat(V['C2ens_RSH'] - V['base_ens']), 'R_minus_baseens': stat(V['C2ens_R'] - V['base_ens']), 'C1RSH_minus_baseens(ref)': stat(V['C1ens_RSH(ref)'] - V['base_ens'])}
lo, hi = out['primary_RSH_minus_R']['ci95']; out['reading'] = 'RSH better than R by >1pt' if lo > 1 else ('R better by >1pt' if hi < -1 else ('equivalent within +-1pt' if lo > -1 and hi < 1 else 'undetermined'))
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1); f = lambda s: f"{s['est']:+.2f} [{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]"
print(a.dataset, 'n=', len(Q), {k: round(v, 1) for k, v in out['acc'].items()}); [print(' ', k, f(out[k])) for k in out if '_minus_' in k]; print('reading:', out['reading'])
