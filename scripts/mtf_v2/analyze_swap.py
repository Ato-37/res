"""Label-vs-position test. In the label-swapped variants (os, ss) the 1st listed option is labelled B, so 'chose label B' and 'chose the 2nd
listed option' are complements. Per video f = share of those two variants answering label B. Rule: CI of mean f above .5 -> letter;
below .5 -> position; contains .5 -> undetermined. Primary: q2l_full and v2q_full per task, CI at 1-.05/4. Usage: analyze_swap.py FILE..."""
import json, sys
import numpy as np
from scipy import stats
for fn in sys.argv[1:]:
    L = [json.loads(l) for l in open(fn)]; task = L[0]["meta"]["task"]; rows = [r for r in L[1:] if "video" in r]
    print(f"== {task} n={len(rows)}")
    letter = lambda v, c: "AB"[int(v[c][1] > v[c][0])]
    pos = lambda v, c: v["labels"].index(letter(v, c))                 # 0 = 1st listed, 1 = 2nd listed
    content = lambda v, c: v["corder"][pos(v, c)]
    for c in ["none", "q2l_full", "v2q_full", "q2l_top10", "v2q_top10"]:
        f = np.array([np.mean([letter(r["variants"][k], c) == "B" for k in ("os", "ss")]) for r in rows])
        h = stats.t.ppf(1 - .025 / 4, len(f) - 1) * stats.sem(f)
        verdict = "LETTER" if f.mean() - h > .5 else ("POSITION" if f.mean() + h < .5 else "undetermined")
        per = {k: (np.mean([letter(r["variants"][k], c) == "B" for r in rows]), np.mean([pos(r["variants"][k], c) == 1 for r in rows]),
                   np.mean([letter(r["variants"][k], c) == r["variants"][k]["gold"] for r in rows])) for k in ("oo", "so", "os", "ss")}
        same = np.mean([content(r["variants"][a], c) == content(r["variants"][b], c) for r in rows for a, b in (("oo", "so"), ("os", "ss"))])
        samel = np.mean([content(r["variants"][a], c) == content(r["variants"][b], c) for r in rows for a, b in (("oo", "os"), ("so", "ss"))])
        print(f" {c:10s} f(label B | labels swapped) {f.mean():.3f} [{f.mean()-h:.3f},{f.mean()+h:.3f}] -> {verdict}{'' if c.endswith('full') else ' (secondary)'}")
        print("    variant: share label B / share 2nd position / accuracy : " + " | ".join(f"{k} {a:.2f}/{b:.2f}/{g:.2f}" for k, (a, b, g) in per.items()))
        print(f"    same content chosen: when contents are swapped {same:.2f}, when labels are swapped {samel:.2f}")
    heads = list(rows[0]["variants"]["oo"]["attn_opt"])
    print(" q2l top heads, no block: share of option attention on the CHOSEN option (0.5 = indifferent), split by where the chosen one is listed")
    for h in heads:
        sh = {0: [], 1: []}
        for r in rows:
            for k in ("oo", "so", "os", "ss"):
                v = r["variants"][k]; p = pos(v, "none"); a = v["attn_opt"][h]
                sh[p].append(a[p] / max(a[0] + a[1], 1e-9))
        print(f"    {h:6s} chosen listed 1st {np.mean(sh[0]):.3f} (n={len(sh[0])}) | 2nd {np.mean(sh[1]):.3f} (n={len(sh[1])})")
