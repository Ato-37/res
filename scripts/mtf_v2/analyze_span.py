"""Per video share2 = share of the 2 variants choosing the 2nd listed option. 'Picks the visible option' predicts share2 up when the 1st option
is blocked and DOWN when the 2nd is blocked. Primary: share2(opt1)-share2(none) and share2(opt2)-share2(none), per task (4 tests, t CI at
1-.05/4). Usage: analyze_span.py FILE..."""
import json, sys
import numpy as np
from scipy import stats
for fn in sys.argv[1:]:
    L = [json.loads(l) for l in open(fn)]; task = L[0]["meta"]["task"]; rows = [r for r in L[1:] if "video" in r]
    print(f"== {task} n={len(rows)}")
    pick = lambda v, c: int(v[c][1] > v[c][0])          # labels are A,B in listed order: 1 = 2nd listed
    S = lambda c: np.array([np.mean([pick(v, c) for v in r["variants"].values()]) for r in rows])
    for c in ["opt1", "opt2"]:
        x = S(c) - S("none"); h = stats.t.ppf(1 - .025 / 4, len(x) - 1) * stats.sem(x)
        print(f" PRIMARY share2({c}) - share2(none) {x.mean():+.3f} [{x.mean()-h:+.3f},{x.mean()+h:+.3f}]")
    for c in ["none", "opt1", "opt2", "both_opts", "stem", "question"]:
        vs = [v for r in rows for v in r["variants"].values()]
        gi = [("AB".index(v["gold"])) for v in vs]
        acc = np.mean([pick(v, c) == g for v, g in zip(vs, gi)]); flip = np.mean([pick(v, c) != pick(v, "none") for v in vs])
        same = np.mean([r["variants"]["oo"]["corder"][pick(r["variants"]["oo"], c)] == r["variants"]["so"]["corder"][pick(r["variants"]["so"], c)] for r in rows])
        d = np.mean([abs((v[c][g] - v[c][1 - g]) - (v["none"][g] - v["none"][1 - g])) for v, g in zip(vs, gi)])
        print(f"   {c:10s} 2nd chosen {S(c).mean():.3f} | accuracy {acc:.3f} | answers changed {flip:.3f} | |d margin| {d:.3f} | same content under swap {same:.2f}")
