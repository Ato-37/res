"""Primary: per video recovery(top10) - mean recovery(random sets), recovery = (d_set - d_full) * sign(base_margin).
t CI at 97.5% (Bonferroni over the 2 pathways); supported = interval above 0. Usage: analyze_loo_confirm_conf.py FILE..."""
import json, sys
import numpy as np
from scipy import stats
for f in sys.argv[1:]:
    rows = [r for r in map(json.loads, open(f)) if "d" in r]
    def ci(x):
        m = x.mean(); h = stats.t.ppf(1 - .025 / 2, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
        return m - h, f"{m:+.4f} [{m-h:+.4f},{m+h:+.4f}]"
    s = np.array([np.sign(r["base_margin"]) for r in rows]); full = np.array([r["d"]["full"] for r in rows])
    top = np.array([r["d"]["top"] for r in rows]); rnd = np.array([np.mean([v for k, v in r["d"].items() if k.startswith("rand")]) for r in rows])
    lo, prim = ci((top - rnd) * s)
    print(rows[0]["path"], rows[0]["task"], "n", len(rows), "| full block conf", ci(full * s)[1], "| recovery top10", ci((top - full) * s)[1], "| recovery random", ci((rnd - full) * s)[1], "| PRIMARY top-random", prim, "| SUPPORTED", bool(lo > 0))
