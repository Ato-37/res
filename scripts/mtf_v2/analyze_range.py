"""Prespecified analysis of flow_range.py. c = d * sign(base_margin) (negative = confidence in the model's own side drops). Unit = video.
Primary (6 tests, Holm): q2l - q2l_null, ff - ff_null, v2q (vs 0; no count-matched control exists). Supported = Holm p < .05 and mean < 0."""
import sys, json, numpy as np
from scipy import stats
rows = {}
for f in sys.argv[1:]:
    for line in open(f):
        r = json.loads(line)
        if "video" in r: rows[(r["task"], r["video"])] = r
def vals(task, key, kind):
    out = []
    for (t, v), r in rows.items():
        if t != task: continue
        s = np.sign(r["base_margin"]) if kind == "conf" else 1.0
        f = (lambda k: abs(r["d"][k])) if kind == "abs" else (lambda k: r["d"][k] * s)
        out.append(f(key[0]) - (f(key[1]) if len(key) > 1 else 0.0))
    return np.array(out)
def line(x):
    ci = stats.t.interval(.95, len(x) - 1, x.mean(), stats.sem(x))
    return f"{x.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] n={len(x)}"
tasks = sorted({t for t, _ in rows})
prim = [(t, k) for t in tasks for k in [("v2q",), ("q2l", "q2l_null"), ("ff", "ff_null")]]
p = {x: stats.ttest_1samp(vals(x[0], x[1], "conf"), 0).pvalue for x in prim}
adj, run = {}, 0
for i, x in enumerate(sorted(prim, key=p.get)):
    run = max(run, min(1, p[x] * (len(prim) - i))); adj[x] = run
for t, k in prim:
    x = vals(t, k, "conf")
    print(f"PRIMARY {t} {'-'.join(k)}: {line(x)} Holm p {adj[(t, k)]:.4g} wilcoxon p {stats.wilcoxon(x).pvalue:.4g} SUPPORTED {adj[(t, k)] < .05 and x.mean() < 0}")
for t in tasks:
    print(f"-- {t} (secondary, descriptive)")
    for k in [("posctl",), ("v2q",), ("q2l",), ("q2l_null",), ("ff",), ("ff_null",)]:
        print(f"   {k[0]:9s} conf {line(vals(t, k, 'conf'))} | signed {line(vals(t, k, 'signed'))} | abs {vals(t, k, 'abs').mean():.4f}")
    for k in [("q2l", "q2l_null"), ("ff", "ff_null")]:
        print(f"   abs {'-'.join(k)} {line(vals(t, k, 'abs'))}")
