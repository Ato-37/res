"""Preregistered analysis of experiments/2026-12-24_contrast_ceiling_plan.md. Run ONLY after the runs have finished.
Usage: analyze_contrast_ceiling.py --md md.jsonl --tvb tvb613.jsonl --g30 stage6_eval.jsonl --out results/contrast_ceiling_summary_YYYYMMDD.json"""
import argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--md', required=True); ap.add_argument('--tvb', required=True); ap.add_argument('--g30', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--seed', type=int, default=20261224); ap.add_argument('--alpha', type=float, default=1.0)
a = ap.parse_args(); rng = np.random.default_rng(a.seed)
ld = lambda p: [d for d in map(json.loads, open(p)) if 'meta' not in d]
def m_of(lp, g): return lp[g] - max(x for j, x in enumerate(lp) if j != g)
def score(o, c, al): return int(np.argmax(np.array(o['lp_orig']) + al * (np.array(o['lp_orig']) - np.array(o[c]))))
def boot(vals, f=np.mean):  # vals: per-video list of per-order arrays -> per-video mean, bootstrap over videos
    v = np.array([np.mean(x) for x in vals]); bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(a.boot)])
    return dict(est=float(v.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=len(v))
def pboot(x, y):  # paired per-video
    d = np.array([np.mean(p) - np.mean(q) for p, q in zip(x, y)]); bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(a.boot)])
    return dict(est=float(d.mean() * 100), ci95=[float(np.percentile(bs, 2.5) * 100), float(np.percentile(bs, 97.5) * 100)], n=len(d))
out = {}
# ---- MD gate
MD = ld(a.md); assert len(MD) == 232, len(MD)
for c in ['lp_rev', 'lp_flip']:
    c1 = [[int(np.argmax(np.array(o['lp_orig']) - np.array(o[c]))) == o['gold'] for o in d['orders']] for d in MD]
    base = [[int(np.argmax(o['lp_orig'])) == o['gold'] for o in d['orders']] for d in MD]
    dd = [[m_of(o['lp_orig'], o['gold']) - m_of(o[c], o['gold']) for o in d['orders']] for d in MD]
    out['MD_' + c] = {'base_acc': boot(base), 'C1_acc': boot(c1), 'd_mean': boot(dd), 'chance': 0.25,
                      'gate_i_C1_lower_gt_chance': boot(c1)['ci95'][0] > 0.25, 'gate_ii_d_lower_gt_0': boot(dd)['ci95'][0] > 0}
    if c == 'lp_flip':  # mirror consistency: pred under flip == horizontal mirror of pred under orig. Option text is not stored; reported via d only.
        pass
# ---- TVBench 613: C2 vs base vs G30
T = ld(a.tvb); G = {(d['task'], d['video']): d for d in ld(a.g30)}; assert len(T) == 613, len(T)
c2 = [[score(o, 'lp_rev', a.alpha) == o['gold'] for o in d['orders']] for d in T]
c1 = [[score(o, 'lp_rev', 0.0) if False else int(np.argmax(np.array(o['lp_orig']) - np.array(o['lp_rev']))) == o['gold'] for o in d['orders']] for d in T]
base = [[int(np.argmax(o['lp_orig'])) == o['gold'] for o in d['orders']] for d in T]
g30 = [[o['G30']['pred'] == o['gold'] for o in G[(d['task'], d['video'])]['orders']] for d in T]
out['TVB613'] = {'base': boot(base), 'C1': boot(c1), 'C2_alpha1': boot(c2), 'G30': boot(g30), 'C2-base_pp': pboot(c2, base), 'G30-base_pp': pboot(g30, base), 'G30-C2_pp': pboot(g30, c2)}
for al in (0.5, 2.0): out['TVB613']['C2_alpha%g_acc' % al] = boot([[score(o, 'lp_rev', al) == o['gold'] for o in d['orders']] for d in T])
lo, hi = out['TVB613']['G30-C2_pp']['ci95']; pp = out['TVB613']['G30-C2_pp']['est']
out['reading'] = 'head injection beats output-level contrast' if lo > 2 else ('output-level contrast >= head injection by >2pt' if hi < -2 else ('equivalent within +-2pt' if (lo > -2 and hi < 2) else 'undetermined'))
# AUC of contrast gap size for C1 correctness (label-free gating potential)
gap = np.array([abs(np.max(np.array(o['lp_orig']) - np.array(o['lp_rev'])) - np.sort(np.array(o['lp_orig']) - np.array(o['lp_rev']))[-2]) for d in T for o in d['orders']]); ok = np.array([int(np.argmax(np.array(o['lp_orig']) - np.array(o['lp_rev']))) == o['gold'] for d in T for o in d['orders']])
r = np.argsort(np.argsort(gap)) + 1; n1 = ok.sum(); n0 = len(ok) - n1; out['TVB613']['gap_AUC_for_C1_correct'] = float((r[ok].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
json.dump(out, open(a.out, 'x'), ensure_ascii=False, indent=1)
f = lambda x: f"{x['est']:.3f} [{x['ci95'][0]:.3f},{x['ci95'][1]:.3f}]"
for c in ['lp_rev', 'lp_flip']: x = out['MD_' + c]; print(f"MD {c}: base {f(x['base_acc'])} C1 {f(x['C1_acc'])} d {f(x['d_mean'])} gate_i={x['gate_i_C1_lower_gt_chance']} gate_ii={x['gate_ii_d_lower_gt_0']}")
x = out['TVB613']; print('TVB613: base', f(x['base']), 'C2', f(x['C2_alpha1']), 'G30', f(x['G30']), '| C2-base', f(x['C2-base_pp']), 'G30-C2', f(x['G30-C2_pp']), 'AUC', round(x['gap_AUC_for_C1_correct'], 3)); print('reading:', out['reading'])
