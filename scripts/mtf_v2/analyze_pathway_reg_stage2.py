"""Stage 2 checks (criteria fixed in experiments/2026-12-08_pathway_reg_run_log.md before the runs)."""
import json, random
mean = lambda x: sum(x) / len(x)
def load(c):
    rows = [json.loads(l) for l in open(f"results/pathway_reg/stage2_{c}_20261208/log.jsonl")]
    tr = [r for r in rows if "k" in r]; mon = {(r["task"], r["video"]): r for r in rows if "monitor_ep" in r}
    return tr, mon
def boot(d, reps=20000, seed=0):
    rr = random.Random(seed); m = len(d)
    s = sorted(sum(d[rr.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return s[int(0.025 * reps)], s[int(0.975 * reps) - 1]
D = {c: load(c) for c in ["C0", "C1", "C2"]}
keys = sorted(D["C0"][1])
assert all(sorted(D[c][1]) == keys for c in D)
for c, (tr, mon) in D.items():
    un = [r["loss"] for r in tr if not r["blocked"]]
    blk = [r["loss"] for r in tr if r["blocked"]]
    a = f"{mean(un[:50]):.3f} -> {mean(un[-50:]):.3f} {'ok' if mean(un[-50:]) < mean(un[:50]) else 'NG'}"
    m = [mon[k] for k in keys]
    print(c, f"(a) unblocked loss first50->last50 {a}; n_blocked={len(blk)}",
          f"| monitor n={len(m)} acc={mean([r['normal_correct'] for r in m]):.3f}",
          " ".join(f"|d|{x}={mean([abs(r[x + '_margin'] - r['normal_margin']) for r in m]):.3f}" for x in ["C1", "C2", "C3", "C4"]))
def shift(c, x): return [abs(D[c][1][k][x + "_margin"] - D[c][1][k]["normal_margin"]) for k in keys]
for other in ["C1", "C2"]:
    d = [a - b for a, b in zip(shift("C0", "C1"), shift(other, "C1"))]; lo, hi = boot(d)
    print(f"(b) |d| under C1 block: C0 - {other}-trained = {mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]")
acc = {c: mean([D[c][1][k]["normal_correct"] for k in keys]) for c in D}
print(f"(c) acc C1 - C0 = {acc['C1'] - acc['C0']:+.3f}")
