"""Stage 1b gate (criterion fixed in experiments/2026-12-08_pathway_reg_run_log.md before the run).
Usage: python3 analyze_pathway_reg_layercheck.py results/pathway_reg/layercheck_*/log.jsonl"""
import json, random, sys

rows = [json.loads(l) for l in open(sys.argv[1])]
n = len(rows)
assert n == len({(r["task"], r["video"]) for r in rows})
shift = {c: [abs(r[f"{c}_margin"] - r["normal_margin"]) for r in rows] for c in ["C1", "C2", "C3", "C4"]}
mean = lambda x: sum(x) / len(x)

def boot(d, reps=20000, seed=0):
    rr = random.Random(seed); m = len(d)
    s = sorted(sum(d[rr.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return s[int(0.025 * reps)], s[int(0.975 * reps) - 1]

def report(label, idx):
    print(f"[{label}] n={len(idx)} acc normal={mean([rows[i]['normal_correct'] for i in idx]):.3f} " +
          " ".join(f"acc_{c}={mean([rows[i][c + '_correct'] for i in idx]):.3f}" for c in shift))
    for c in shift:
        print(f"  mean|d margin| {c} = {mean([shift[c][i] for i in idx]):.3f}; answers changed {sum(rows[i][c + '_pred'] != rows[i]['normal_pred'] for i in idx)}")
    for a, b in [("C1", "C2"), ("C3", "C4")]:
        d = [shift[a][i] - shift[b][i] for i in idx]; lo, hi = boot(d)
        print(f"  {a}-{b}: {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return idx

report("all", list(range(n)))
for t in sorted({r["task"] for r in rows}):
    report(t, [i for i, r in enumerate(rows) if r["task"] == t])
d = [x - y for x, y in zip(shift["C1"], shift["C2"])]
ok = boot(d)[0] > 0 and mean(shift["C1"]) >= 2 * mean(shift["C2"])
print("GATE", "PASS" if ok else "FAIL", f"ratio={mean(shift['C1']) / max(mean(shift['C2']), 1e-9):.2f}")
