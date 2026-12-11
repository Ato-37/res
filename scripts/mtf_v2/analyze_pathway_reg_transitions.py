"""Exploratory (post hoc, not preregistered) wrong->right / right->wrong counts from the saved v3h test logs.
Usage: python3 analyze_pathway_reg_transitions.py results/pathway_reg"""
import json, random, sys
from collections import defaultdict
root = sys.argv[1]
mean = lambda x: sum(x) / len(x)
def rows(n): return {(r["task"], r["video"], r["order_idx"]): r for r in map(json.loads, open(f"{root}/{n}/log.jsonl"))}
L = {"base": [rows("v3h_test_base_20261210")], **{c: [rows(f"v3h_test_{c}_s{s}_20261210") for s in (0, 1)] for c in ("C0", "C3", "C4")}}
TASKS = sorted({k[0] for k in L["base"][0]})
def boot(d, reps=10000):
    r = random.Random(0); m = len(d); s = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return s[int(.025 * reps)], s[int(.975 * reps) - 1]
def summarise(pairs):
    """pairs: list (per seed) of {item: [(before_correct, after_correct), ...]} -> per item rates averaged over seeds"""
    items = sorted(pairs[0])
    up = [mean([mean([(not b) and a for b, a in p[i]]) for p in pairs]) for i in items]
    dn = [mean([mean([b and (not a) for b, a in p[i]]) for p in pairs]) for i in items]
    lo, hi = boot([u - d for u, d in zip(up, dn)])
    return f"x->o {100*mean(up):5.1f}  o->x {100*mean(dn):5.1f}  net {100*(mean(up)-mean(dn)):+5.1f} [{100*lo:+.1f},{100*hi:+.1f}]"

def within(model, block, task=None):  # path effect: blocked answer -> normal answer (original option order only)
    out = []
    for R in L[model]:
        d = {}
        for k, r in R.items():
            if k[2] == 0 and (task is None or k[0] == task): d[k[:2]] = [(r[f"{block}_correct"], r["normal_correct"])]
        out.append(d)
    return summarise(out)
def between(A, B, task=None, seeds=None):  # model A -> model B, all option orders
    out = []
    for sa, sb in (seeds or [(0, 0), (1, 1)]):
        RA, RB = L[A][min(sa, len(L[A]) - 1)], L[B][min(sb, len(L[B]) - 1)]
        d = defaultdict(list)
        for k in RA:
            if task is None or k[0] == task: d[k[:2]].append((RA[k]["normal_correct"], RB[k]["normal_correct"]))
        out.append(d)
    return summarise(out)

NAMES = {"C3": "top10", "C4": "random10", "C1": "layers15-24"}
print("== 1. path effect inside each model (blocked -> normal; % of 579 videos, original option order)")
for m in L:
    for b in ("C3", "C4", "C1"): print(f"{m:5s} {NAMES[b]:12s} {within(m, b)}")
print("== 1b. same, by task (block = top10)")
for t in TASKS:
    for m in ("base", "C0", "C3"): print(f"{t:18s} {m:5s} {within(m, 'C3', t)}")
print("== 2. training effect (model A -> model B; % of video x option order)")
for A, B in (("base", "C0"), ("base", "C3"), ("base", "C4"), ("C4", "C3"), ("C0", "C3")): print(f"{A:4s}->{B:4s} {between(A, B)}")
print("noise floor C0 seed0->seed1", between("C0", "C0", seeds=[(0, 1)]))
print("== 2b. by task")
for t in TASKS:
    for A, B in (("base", "C0"), ("C4", "C3")): print(f"{t:18s} {A:4s}->{B:3s} {between(A, B, t)}")
    print(f"{t:18s} seed noise  {between('C0', 'C0', t, seeds=[(0, 1)])}")
