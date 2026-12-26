"""Descriptive (post-hoc, label-using) d-bin decomposition of the G30 gain: d = m(orig) - m(rev) per (question, order) from the contrast runs; G30/base predictions from stage6 eval (TVBench 613) and tomato_pairwise (570). Prints share, base/G30 accuracy, up/down flip rates, per-bin effect and contribution; plus reweighting counterfactuals. Not preregistered."""
import json, numpy as np
O = '/home/ato121/external/mtf_v2/outputs/'; ld = lambda p: [json.loads(l) for l in open(O + p)][1:]
BINS = [('d<=-1', lambda d: d <= -1), ('-1<d<-0.2', lambda d: (d > -1) & (d < -0.2)), ('|d|<=0.2', lambda d: abs(d) <= 0.2), ('0.2<d<=1', lambda d: (d > 0.2) & (d <= 1)), ('d>1', lambda d: d > 1)]
def build(ceil, runs):
    C = {(r['task'], r['video']): r for r in ceil}; rows = []
    for r in runs:
        for o, co in zip(r['orders'], C[(r['task'], r['video'])]['orders']):
            assert o['gold'] == co['gold'] and o['order'] == co['order']; lo, lr, g = np.array(co['lp_orig']), np.array(co['lp_rev']), o['gold']
            m = lambda lp: lp[g] - np.max(np.delete(lp, g)); rows.append((m(lo) - m(lr), o['base']['pred'] == g, o['G30']['pred'] == g))
    return np.array(rows, float)
def table(R, name):
    d = R[:, 0]; n = len(d); print(f"\n{name} n={n} base={100*R[:,1].mean():.1f} G30={100*R[:,2].mean():.1f} net={100*(R[:,2]-R[:,1]).mean():+.2f}"); eff, sh = [], []
    for lab, f in BINS:
        s = f(d); b, g = R[s, 1], R[s, 2]; e = 100 * (g - b).mean() if s.any() else 0.0; eff.append(e); sh.append(s.mean())
        print(f"{lab:10s} share={100*s.mean():5.1f} base={100*b.mean():5.1f} G30={100*g.mean():5.1f} up={100*((b==0)&(g==1)).sum()/n:4.1f} down={100*((b==1)&(g==0)).sum()/n:4.1f} effect={e:+7.2f} contrib={e*s.mean():+6.2f}")
    return np.array(eff), np.array(sh)
tv = build(ld('contrast_ceiling_20261224/tvb613.jsonl'), ld('stage6_gradsearch_20261221/eval.jsonl')); tm = build(ld('contrast_tomato_20261225/run.jsonl'), ld('tomato_pairwise_20261223/run.jsonl'))
et, st = table(tv, 'TVBench G30'); em, sm = table(tm, 'TOMATO G30')
print(f"\nTVBench per-bin effect x TOMATO d-distribution = {np.dot(et,sm):+.2f}; TOMATO per-bin effect x TVBench d-distribution = {np.dot(em,st):+.2f}")
