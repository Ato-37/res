"""v3 dataset-adaptation check (exploratory, fixed BEFORE the test results were read; see
experiments/2026-12-09_pathway_reg_v3_protocol.md, 'データセットへの慣れの確認').
Uses only normal-condition rows of the order-balanced test logs.
Usage: python3 analyze_pathway_reg_v3_adaptation.py NAME=LOG.jsonl [NAME=LOG.jsonl ...]   (first = base)
Per model: order-averaged accuracy, original-order accuracy, letter-locked rate (same letter under every order),
content-consistent rate (same option content under every order) and accuracy among consistent items,
letter-A rate. Video-bootstrap 95% CIs (20,000, seed 0) for differences from the first model (the base)."""
import json, random, sys
from collections import defaultdict

def load(path):
    items = defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        items[(r["task"], r["video"])].append(r)
    out = {}
    for k, rs in items.items():
        rs.sort(key=lambda r: r["order_idx"])
        n = rs[0]["n_options"]
        if len(rs) != (2 if n == 2 else n):
            continue  # incomplete item (job still running)
        L = "ABCD"
        # content index chosen under each order: order[j] = original option placed at letter j
        content = [r["order"][L.index(r["normal_pred"])] for r in rs]
        gt_content = [r["order"][L.index(r["gt"])] for r in rs]
        out[k] = dict(
            n=n,
            acc_avg=sum(r["normal_correct"] for r in rs) / len(rs),
            acc_orig=float(rs[0]["normal_correct"]),
            letter_locked=float(len({r["normal_pred"] for r in rs}) == 1),
            consistent=float(len(set(content)) == 1),
            consistent_correct=float(len(set(content)) == 1 and content[0] == gt_content[0]),
            letterA=sum(r["normal_pred"] == "A" for r in rs) / len(rs),
        )
    return out

def boot(vals, reps=20000, seed=0):
    rr = random.Random(seed); m = len(vals)
    s = sorted(sum(vals[rr.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return s[int(0.025 * reps)], s[int(0.975 * reps) - 1]

args = [a.split("=", 1) for a in sys.argv[1:]]
data = {n: load(p) for n, p in args}
keys = sorted(set.intersection(*[set(d) for d in data.values()]))
print(f"items common to all logs: {len(keys)}")
base = args[0][0]
mean = lambda x: sum(x) / len(x)
for task in [None] + sorted({k[0] for k in keys}):
    ks = [k for k in keys if task is None or k[0] == task]
    print(f"\n=== {task or 'ALL'} (n={len(ks)})")
    print(f"{'model':16s} {'acc_avg':>7s} {'acc_orig':>8s} {'lettLock':>8s} {'consist':>7s} {'acc|cons':>8s} {'P(A)':>6s}")
    for n, d in data.items():
        cons = [d[k] for k in ks if d[k]["consistent"]]
        accc = mean([c["consistent_correct"] for c in cons]) if cons else float("nan")
        print(f"{n:16s} {mean([d[k]['acc_avg'] for k in ks]):7.3f} {mean([d[k]['acc_orig'] for k in ks]):8.3f} "
              f"{mean([d[k]['letter_locked'] for k in ks]):8.3f} {mean([d[k]['consistent'] for k in ks]):7.3f} {accc:8.3f} {mean([d[k]['letterA'] for k in ks]):6.3f}")
    for n, d in list(data.items())[1:]:
        for m in ("acc_avg", "letter_locked", "consistent_correct"):
            diff = [d[k][m] - data[base][k][m] for k in ks]
            lo, hi = boot(diff)
            print(f"  {n} - {base} {m:18s} {mean(diff):+.3f} [{lo:+.3f},{hi:+.3f}]")
