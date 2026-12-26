"""Label-free order-ensemble analysis (plan: experiments/2026-12-26_label_free_ensemble_plan.md). 2-option, 2 option orders. Content-level score = sum over orders of lp_orig + alpha*(lp_orig-lp_rev).
--dataset tvbench (exploratory) | tomato (preregistered one-shot). Cluster = video (tvbench) / cluster from cohort_meta (tomato)."""
import argparse, json, numpy as np
O = '/home/ato121/external/mtf_v2/outputs/'; ld = lambda p: [json.loads(l) for l in open(O + p)][1:]
ap = argparse.ArgumentParser(); ap.add_argument('--dataset', choices=['tvbench', 'tomato'], required=True); ap.add_argument('--out', required=True); ap.add_argument('--alpha', type=float, default=1.0)
ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261226); a = ap.parse_args(); rng = np.random.default_rng(a.seed)
rows = ld('contrast_ceiling_20261224/tvb613.jsonl') if a.dataset == 'tvbench' else ld('contrast_tomato_20261225/run.jsonl')
meta = {(m['task'], m['ordinal']): m['cluster'] for m in json.load(open(O + 'tomato_pairwise_20261223/cohort_meta.json'))} if a.dataset == 'tomato' else None
am = lambda x: int(np.argmax(x)); Q = []
for r in rows:
    o0, o1 = r['orders'][:2]
    if o0['n_options'] != 2: continue
    lo = [np.array(o0['lp_orig']), np.array(o1['lp_orig'])[::-1]]; lr = [np.array(o0['lp_rev']), np.array(o1['lp_rev'])[::-1]]; g = o0['gold']; assert o1['gold'] == 1 - g
    Q.append(dict(lo=lo, lr=lr, g=g, cl=(meta[(r['task'], r['video'])] if meta else (r['task'], r['video'])), task=r['task']))
sc = lambda q, k, al: q['lo'][k] + al * (q['lo'][k] - q['lr'][k])
M = {'base': lambda q: np.mean([am(q['lo'][k]) == q['g'] for k in (0, 1)]), 'C2_per_order': lambda q: np.mean([am(sc(q, k, a.alpha)) == q['g'] for k in (0, 1)]),
     'base_ens': lambda q: float(am(q['lo'][0] + q['lo'][1]) == q['g']), 'C2_ens': lambda q: float(am(sc(q, 0, a.alpha) + sc(q, 1, a.alpha)) == q['g']),
     'C1_ens(ref)': lambda q: float(am((q['lo'][0] - q['lr'][0]) + (q['lo'][1] - q['lr'][1])) == q['g'])}
V = {k: np.array([f(q) * 100 for q in Q]) for k, f in M.items()}; cl = sorted({q['cl'] for q in Q}, key=str); ci = {c: i for i, c in enumerate(cl)}; idx = np.array([ci[q['cl']] for q in Q])
def stat(x):
    s = np.bincount(idx, x, len(cl)); c = np.bincount(idx, minlength=len(cl)); bs = []
    for _ in range(a.boot): i = rng.integers(0, len(cl), len(cl)); bs.append(s[i].sum() / c[i].sum())
    return dict(est=float(x.mean()), ci95=[float(v) for v in np.percentile(bs, [2.5, 97.5])])
out = {'dataset': a.dataset, 'n': len(Q), 'n_clusters': len(cl), 'alpha': a.alpha, 'acc': {k: float(v.mean()) for k, v in V.items()},
       'primary_C2ens_minus_baseens': stat(V['C2_ens'] - V['base_ens']), 'C2ens_minus_C2_per_order': stat(V['C2_ens'] - V['C2_per_order']), 'C2ens_minus_base': stat(V['C2_ens'] - V['base']),
       'baseens_minus_base': stat(V['base_ens'] - V['base']), 'C1ens_minus_baseens(ref)': stat(V['C1_ens(ref)'] - V['base_ens'])}
lo_, hi_ = out['primary_C2ens_minus_baseens']['ci95']; e = out['primary_C2ens_minus_baseens']['est']
out['reading'] = 'contrast adds beyond position-debias (lower>0 and est>=+0.5)' if lo_ > 0 and e >= 0.5 else ('equivalent within +-1pt' if lo_ > -1 and hi_ < 1 else 'undetermined')
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1); f = lambda s: f"{s['est']:+.2f} [{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]"
print(a.dataset, 'n=', len(Q), {k: round(v, 1) for k, v in out['acc'].items()}); [print(' ', k, f(out[k])) for k in out if k.startswith(('primary', 'C2ens_', 'baseens_', 'C1ens'))]; print('reading:', out['reading'])
