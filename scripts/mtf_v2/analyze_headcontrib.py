"""Preregistered analysis of experiments/2026-12-22_g30_head_contribution_plan.md (revision 2026-12-24). Run ONLY after the run has finished.
a_h = m(single head h) - m(base); b_h = m(G30) - m(G30 minus h); m = gold margin; unit = video cluster (cohort_meta cluster).
Primary: split-half (clusters split at random, seed 20261224) Spearman of per-head a and of per-head b; both >= 0.5.
Usage: analyze_headcontrib.py --jsonl run.jsonl --meta cohort_meta.json --sets stage6_sets_grad_20261221.json --out results/headcontrib_summary_YYYYMMDD.json"""
import argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--jsonl', required=True); ap.add_argument('--meta', required=True); ap.add_argument('--sets', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--expect', type=int, default=570); ap.add_argument('--boot', type=int, default=5000); ap.add_argument('--seed', type=int, default=20261224)
a = ap.parse_args(); rng = np.random.default_rng(a.seed)
meta = {(m['task'], m['ordinal']): m['cluster'] for m in json.load(open(a.meta))}
R = [d for d in map(json.loads, open(a.jsonl)) if 'meta' not in d]
if len(R) != a.expect: raise SystemExit(f'STOP: {len(R)} != {a.expect}')
G30 = json.load(open(a.sets))['sets']['G30']
A = np.zeros((len(R), 30)); B = np.zeros((len(R), 30)); Rn = np.zeros((len(R), 30)); full = np.zeros(len(R)); cl = []
for i, d in enumerate(R):
    o = d['orders']; base = np.mean([x['base']['m'] for x in o]); g = np.mean([x['G30']['m'] for x in o]); full[i] = g - base
    A[i] = np.mean([[s['m'] - x['base']['m'] for s in x['single']] for x in o], 0); B[i] = np.mean([[x['G30']['m'] - s['m'] for s in x['loo']] for x in o], 0)
    Rn[i] = np.mean([[s['m'] - x['base']['m'] for s in x['rand']] for x in o], 0); cl.append(meta[(d['task'], d['video'])])
cl = np.array(cl); uc = np.unique(cl)
def rank(v): return np.argsort(np.argsort(v)).astype(float)
def rho(x, y): return float(np.corrcoef(rank(x), rank(y))[0, 1])
def split_rho(X):
    perm = rng.permutation(uc); h1 = np.isin(cl, perm[:len(perm) // 2]); return rho(X[h1].mean(0), X[~h1].mean(0))
prim_a = split_rho(A); prim_b = split_rho(B)
many = [(split_rho(A), split_rho(B)) for _ in range(200)]
def ci(X):
    idx = {c: np.where(cl == c)[0] for c in uc}; bs = []
    for _ in range(a.boot):
        s = rng.integers(0, len(uc), len(uc)); ii = np.concatenate([idx[uc[j]] for j in s]); bs.append(X[ii].mean(0))
    bs = np.array(bs); return np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
la, ha = ci(A); lb, hb = ci(B)
heads = [{'layer': l, 'head': h, 'a': float(A[:, j].mean()), 'a_ci': [float(la[j]), float(ha[j])], 'b': float(B[:, j].mean()), 'b_ci': [float(lb[j]), float(hb[j])]} for j, (l, h) in enumerate(G30)]
rand_means = Rn.mean(0)
out = {'n_questions': len(R), 'n_clusters': int(len(uc)), 'primary': {'split_half_rho_a': prim_a, 'split_half_rho_b': prim_b, 'threshold': 0.5, 'passed': bool(prim_a >= 0.5 and prim_b >= 0.5)},
       'split_half_200_mean_rho': [float(np.mean([m[0] for m in many])), float(np.mean([m[1] for m in many]))],
       'G30_total_shift_mean': float(full.mean()), 'sum_single_a': float(A.mean(0).sum()), 'sum_loo_b': float(B.mean(0).sum()),
       'additivity_ratio_sum_a_over_total': float(A.mean(0).sum() / full.mean()) if abs(full.mean()) > 1e-9 else None,
       'top10_G10_share_of_sum_a': float(A.mean(0)[:10].sum() / A.mean(0).sum()) if abs(A.mean(0).sum()) > 1e-9 else None,
       'rank_corr_a_vs_b_over_heads': rho(A.mean(0), B.mean(0)), 'rand_single_mean': float(rand_means.mean()), 'rand_single_sd': float(rand_means.std()), 'rand_single_abs_max': float(np.abs(rand_means).max()),
       'n_G30_heads_a_above_rand_abs_max': int((A.mean(0) > np.abs(rand_means).max()).sum()), 'heads': heads,
       'layer_groups': {k: float(sum(A.mean(0)[j] for j, (l, h) in enumerate(G30) if lo <= l <= hi)) for k, (lo, hi) in {'L14-16': (14, 16), 'L17-20': (17, 20), 'L21-31': (21, 31)}.items()}}
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1)
print(f"primary: split-half rho a={prim_a:.2f} b={prim_b:.2f} passed={out['primary']['passed']} (200-split mean {out['split_half_200_mean_rho'][0]:.2f}/{out['split_half_200_mean_rho'][1]:.2f})")
print(f"G30 total shift {out['G30_total_shift_mean']:+.4f} nat; sum single {out['sum_single_a']:+.4f}; sum loo {out['sum_loo_b']:+.4f}; top10 share {out['top10_G10_share_of_sum_a']}")
print(f"random-head singles: mean {out['rand_single_mean']:+.4f} sd {out['rand_single_sd']:.4f}; heads above random |max|: {out['n_G30_heads_a_above_rand_abs_max']}/30; layer groups {out['layer_groups']}")
for h in sorted(heads, key=lambda x: -x['a'])[:10]: print(f"  L{h['layer']}H{h['head']} a={h['a']:+.4f} [{h['a_ci'][0]:+.4f},{h['a_ci'][1]:+.4f}] b={h['b']:+.4f}")
