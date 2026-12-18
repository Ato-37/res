"""Stage 2b head sets (frozen before accuracy): D90 = D100 minus C; E_D90 = layer-matched random heads outside D100 and C (seed 104)."""
import json, random, sys
src, dst = sys.argv[1], sys.argv[2]; S = json.load(open(src))["sets"]; NH, L = 32, 32
t = lambda k: [tuple(x) for x in S[k]]
C, D100 = t("C"), t("D100"); D90 = [x for x in D100 if x not in set(C)]; assert len(D90) == 90
def matched(S_, exclude, seed):
    rr = random.Random(seed); need = {}
    for l, _ in S_: need[l] = need.get(l, 0) + 1
    free = {l: [h for h in range(NH) if (l, h) not in exclude] for l in range(L)}; taken = {l: 0 for l in range(L)}; out = []; overflow = 0
    for l in sorted(need): k = min(need[l], len(free[l])); overflow += need[l] - k; taken[l] = k
    for l in sorted(need):
        if overflow == 0: break
        for l2 in sorted(range(L), key=lambda x: (abs(x - l), x)):
            add = min(len(free[l2]) - taken[l2], overflow); taken[l2] += add; overflow -= add
            if overflow == 0: break
    for l in range(L):
        if taken[l]: out += [(l, h) for h in rr.sample(free[l], taken[l])]
    assert len(out) == len(S_); return out
E90 = matched(D90, set(D100) | set(C), 104)
assert not set(E90) & (set(D100) | set(C))
out = {"from": src, "seed_E_D90": 104, "sets": {"C": S["C"], "E_C": S["E_C"], "D90": [list(x) for x in D90], "E_D90": [list(x) for x in E90]}}
json.dump(out, open(dst, "x")); print({k: len(v) for k, v in out["sets"].items()})
