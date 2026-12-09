"""v3 stage-1b gate (criterion fixed in experiments/2026-12-09_pathway_reg_v3_protocol.md before the run):
PASS = paired (C1-C2) video-bootstrap 95% CI lower bound > 0 AND mean C1 shift >= 2 x mean C2 shift. Usage: python3 analyze_pathway_reg_v3_gate.py LOG.jsonl"""
import json, random, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
assert len({(r["task"], r["video"]) for r in rows}) == len(rows)
mean = lambda x: sum(x) / len(x)
def boot(d, reps=20000, seed=0):
    rr = random.Random(seed); m = len(d)
    s = sorted(sum(d[rr.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return s[int(0.025 * reps)], s[int(0.975 * reps) - 1]
def rep(label, rs):
    sh = {c: [abs(r[f"{c}_margin"] - r["normal_margin"]) for r in rs] for c in ("C1", "C2")}
    d = [a - b for a, b in zip(sh["C1"], sh["C2"])]; lo, hi = boot(d)
    chg = {c: sum(r[f"{c}_pred"] != r["normal_pred"] for r in rs) for c in ("C1", "C2")}
    print(f"[{label}] n={len(rs)} acc normal={mean([r['normal_correct'] for r in rs]):.3f} C1blk={mean([r['C1_correct'] for r in rs]):.3f} C2blk={mean([r['C2_correct'] for r in rs]):.3f} | "
          f"mean|d| C1={mean(sh['C1']):.3f} C2={mean(sh['C2']):.3f} ratio={mean(sh['C1']) / max(mean(sh['C2']), 1e-9):.1f} | C1-C2 {mean(d):+.3f} [{lo:+.3f},{hi:+.3f}] | answers changed C1 {chg['C1']} C2 {chg['C2']}")
    return lo, mean(sh["C1"]), mean(sh["C2"])
lo, m1, m2 = rep("all", rows)
for t in sorted({r["task"] for r in rows}): rep(t, [r for r in rows if r["task"] == t])
print("GATE", "PASS" if lo > 0 and m1 >= 2 * m2 else "FAIL")
