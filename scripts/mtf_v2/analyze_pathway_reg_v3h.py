"""Frozen v3h analysis (experiments/2026-12-10_pathway_reg_v3h_protocol.md). Written before any v3h output exists.
Usage: python3 analyze_pathway_reg_v3h.py ROOT --v3_root V3ROOT [--gate]
ROOT holds v3h_{gate,test_*}_20261210/log.jsonl; V3ROOT holds the earlier v3_test_* logs (reproduction check)."""
import argparse, json, random
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--v3_root", default=""); ap.add_argument("--gate", action="store_true"); a = ap.parse_args()
mean = lambda x: sum(x) / len(x)
def rows(root, name): return [json.loads(l) for l in open(f"{root}/{name}/log.jsonl")]
def boot(d, reps=20000, lo=0.025, hi=0.975):
    r = random.Random(0); m = len(d); s = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return s[int(lo * reps)], s[int(hi * reps) - 1]
def perm(d, reps=100000):
    r = random.Random(0); obs = abs(sum(d)); c = 0
    for _ in range(reps): c += abs(sum(x if r.random() < 0.5 else -x for x in d)) >= obs - 1e-12
    return (c + 1) / (reps + 1)

if a.gate:
    R = rows(a.root, "v3h_gate_20261210")
    s3 = [abs(r["C3_margin"] - r["normal_margin"]) for r in R]; s4 = [abs(r["C4_margin"] - r["normal_margin"]) for r in R]
    lo, hi = boot([x - y for x, y in zip(s3, s4)])
    print(f"gate: n={len(R)} |shift| top10={mean(s3):.3f} random10={mean(s4):.3f} diff CI[{lo:.3f},{hi:.3f}] changed top10={sum(r['C3_pred']!=r['normal_pred'] for r in R)} random10={sum(r['C4_pred']!=r['normal_pred'] for r in R)}")
    print("GATE PASS" if lo > 0 and mean(s3) >= 2 * mean(s4) else "GATE FAIL")
    raise SystemExit

def acc(R):
    d = defaultdict(list)
    for r in R: d[(r["task"], r["video"])].append(float(r["normal_correct"]))
    return {k: mean(v) for k, v in d.items()}
def changed(R, block): return {(r["task"], r["video"]): float(r[f"{block}_pred"] != r["normal_pred"]) for r in R if r["order_idx"] == 0}
names = {"base": ["v3h_test_base_20261210"], **{c: [f"v3h_test_{c}_s{s}_20261210" for s in (0, 1)] for c in ("C0", "C3", "C4")}}
L = {c: [rows(a.root, n) for n in ns] for c, ns in names.items()}
def avg(c, f):
    per = [f(R) for R in L[c]]; keys = set(per[0])
    assert all(set(p) == keys for p in per) and len(keys) == 579, (c, len(keys))
    return {k: mean([p[k] for p in per]) for k in keys}

if a.v3_root:  # integrity: base and C0 normal predictions must reproduce the earlier v3 evaluation
    for new, old in [("v3h_test_base_20261210", "v3_test_base_20261209")] + [(f"v3h_test_C0_s{s}_20261210", f"v3_test_C0_s{s}_20261209") for s in (0, 1)]:
        o = {(r["task"], r["video"], r["order_idx"]): r["normal_pred"] for r in rows(a.v3_root, old)}
        n = {(r["task"], r["video"], r["order_idx"]): r["normal_pred"] for r in rows(a.root, new)}
        assert set(o) == set(n); same = mean([o[k] == n[k] for k in o])
        print(f"reproduction {new}: {100*same:.2f}% same", "OK" if same >= 0.995 else "MISMATCH: do not interpret")

A = {c: avg(c, acc) for c in L}; D10 = {c: avg(c, lambda R: changed(R, "C3")) for c in L}; DR = {c: avg(c, lambda R: changed(R, "C4")) for c in L}; DL = {c: avg(c, lambda R: changed(R, "C1")) for c in L}
for c in L: print(f"{c:5s} accuracy={100*mean(list(A[c].values())):.1f}  changed: top10 block={100*mean(list(D10[c].values())):.1f} random10 block={100*mean(list(DR[c].values())):.1f} layer block={100*mean(list(DL[c].values())):.1f}")
pc = mean(list(D10["base"].values())), mean(list(DR["base"].values()))
print("positive control (base: top10 block changes >=5x more answers than random10):", "PASS" if pc[0] >= 5 * pc[1] and pc[0] > 0.1 else "FAIL")
def compare(label, X, Y):
    d = [X[k] - Y[k] for k in sorted(X)]; lo, hi = boot(d); l9, h9 = boot(d, lo=0.05, hi=0.95); p = perm(d)
    print(f"{label}: {100*mean(d):+.2f}pt 95%CI[{100*lo:+.2f},{100*hi:+.2f}] p={p:.5f} 90%CI[{100*l9:+.2f},{100*h9:+.2f}] {'equivalent (+-3pt)' if l9 > -0.03 and h9 < 0.03 else 'not shown equivalent'}")
    return p
print("== primary"); compare("accuracy C3-C4", A["C3"], A["C4"])
print("== secondary (Holm, 3)")
ps = {"dependence top10 block C3-C4": compare("dependence top10 block C3-C4", D10["C3"], D10["C4"]),
      "accuracy C3-C0": compare("accuracy C3-C0", A["C3"], A["C0"]),
      "dependence layer block C3-C4": compare("dependence layer block C3-C4", DL["C3"], DL["C4"])}
prev = 0
for i, (k, p) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
    prev = max(prev, min(1, (3 - i) * p)); print(f"  Holm p {k}: {prev:.5f}")
for t in sorted({k[0] for k in A["C3"]}):
    ks = [k for k in A["C3"] if k[0] == t]
    print(f"  {t:18s} n={len(ks)} accuracy C3-C4 {100*mean([A['C3'][k]-A['C4'][k] for k in ks]):+.1f} | top10-block change C3 {100*mean([D10['C3'][k] for k in ks]):.1f} C4 {100*mean([D10['C4'][k] for k in ks]):.1f}")
