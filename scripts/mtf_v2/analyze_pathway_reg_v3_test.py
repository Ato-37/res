"""v3 frozen test analysis (protocol: experiments/2026-12-09_pathway_reg_v3_protocol.md '解析').
Usage: python3 analyze_pathway_reg_v3_test.py ROOT [--seeds 0 1]   ROOT contains v3_test_{base,C0_s0,...}_20261209/log.jsonl
Item score = mean over the order-balanced evaluations of one (task, video); a model's score = mean over seeds.
Primary: C1 - C2 on that score. Holm family of 3: C1-C0, C0-base, C1-C0 under C1 block (original order only).
Inference: video bootstrap 95% CI (20,000, seed 0), sign-flip permutation (100,000, two-sided, seed 0); AA also
clustered by performance (video id without the camera field); equivalence margin +-3 points (90% CI inside => equivalent)."""
import json, random, re, sys, os
from collections import defaultdict
root = sys.argv[1]
seeds = [int(x) for x in sys.argv[sys.argv.index("--seeds") + 1:]] if "--seeds" in sys.argv else [0, 1]

def load(name, block=False):
    p = f"{root}/v3_test_{name}_20261209/log.jsonl"
    items = defaultdict(list)
    for l in open(p):
        r = json.loads(l)
        if block:
            if r["order_idx"] == 0: items[(r["task"], r["video"])].append(float(r["C1_correct"]))
        else:
            items[(r["task"], r["video"])].append(float(r["normal_correct"]))
    exp = {"normal": None}
    return {k: sum(v) / len(v) for k, v in items.items()}, {k: len(v) for k, v in items.items()}

def model(cond, block=False):
    if cond == "base": s, n = load("base", block); return s
    per = [load(f"{cond}_s{s}", block)[0] for s in seeds]
    keys = set.intersection(*[set(p) for p in per])
    return {k: sum(p[k] for p in per) / len(per) for k in keys}

def per_seed(cond, s, block=False): return load(f"{cond}_s{s}", block)[0]
mean = lambda x: sum(x) / len(x)
def boot(d, reps=20000, seed=0, lo=0.025, hi=0.975):
    r = random.Random(seed); m = len(d)
    s = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return s[int(lo * reps)], s[int(hi * reps) - 1]
def cboot(d, cl, reps=20000, seed=0):
    g = defaultdict(list)
    for x, c in zip(d, cl): g[c].append(x)
    G = list(g.values()); r = random.Random(seed); m = len(G); out = []
    for _ in range(reps):
        sm = n = 0
        for _ in range(m):
            gg = G[r.randrange(m)]; sm += sum(gg); n += len(gg)
        out.append(sm / n)
    out.sort(); return out[int(0.025 * reps)], out[int(0.975 * reps) - 1]
def perm(d, reps=100000, seed=0):
    r = random.Random(seed); obs = abs(sum(d)); m = len(d); c = 0
    for _ in range(reps):
        s = sum(x if r.random() < 0.5 else -x for x in d)
        c += abs(s) >= obs - 1e-12
    return (c + 1) / (reps + 1)
def perf(k): return re.sub(r"C\d+", "", k[1]) if k[0] == "Action Antonym" else k[1]

def compare(label, A, B, cluster_tasks=("Action Antonym",)):
    ks = sorted(set(A) & set(B)); d = [A[k] - B[k] for k in ks]
    lo, hi = boot(d); l90, h90 = boot(d, lo=0.05, hi=0.95); p = perm(d)
    eq = "同等(±3点)" if l90 > -0.03 and h90 < 0.03 else "同等とは言えない"
    print(f"{label}: n={len(ks)} diff={100*mean(d):+.2f}pt 95%CI[{100*lo:+.2f},{100*hi:+.2f}] perm p={p:.4f} | 90%CI[{100*l90:+.2f},{100*h90:+.2f}] {eq}")
    aa = [(x, perf(k)) for x, k in zip(d, ks) if k[0] in cluster_tasks]
    if aa:
        l, h = cboot([a for a, _ in aa], [c for _, c in aa]); print(f"    AA 演技クラスタ bootstrap 95%CI[{100*l:+.2f},{100*h:+.2f}] (n_video={len(aa)}, n_cluster={len({c for _, c in aa})})")
    return p, mean(d)

M = {c: model(c) for c in ("base", "C0", "C1", "C2")}
print("== モデル別 順序平均の正答率 (n =", len(set.intersection(*[set(m) for m in M.values()])), "動画)")
tasks = sorted({k[0] for k in M["base"]})
for c, m in M.items():
    print(f"  {c:5s} all={100*mean(list(m.values())):.1f}  " + "  ".join(f"{t[:14]}={100*mean([v for k, v in m.items() if k[0]==t]):.1f}({sum(1 for k in m if k[0]==t)})" for t in tasks))
print("\n== 主解析: C1 - C2 (順序均衡の正答率、seed 平均)"); compare("C1-C2", M["C1"], M["C2"])
print("  seed別:"); [compare(f"  seed{s} C1-C2", per_seed("C1", s), per_seed("C2", s)) for s in seeds]
print("\n== 副解析 (Holm 3本)")
p1, _ = compare("(i)   C1-C0", M["C1"], M["C0"]); p2, _ = compare("(ii)  C0-base", M["C0"], M["base"])
B1, B0 = model("C1", True), model("C0", True); p3, _ = compare("(iii) C1-C0 under C1 block (original order)", B1, B0)
ps = sorted([("i", p1), ("ii", p2), ("iii", p3)], key=lambda x: x[1]); prev = 0; adj = {}
for i, (n, p) in enumerate(ps): prev = max(prev, min(1, (3 - i) * p)); adj[n] = prev
print("  Holm 補正 p:", {k: round(v, 4) for k, v in adj.items()})
print("\n== 記述: タスク別 C1-C2 (順序平均、pt)")
for t in tasks:
    ks = [k for k in M["C1"] if k[0] == t]; d = [M["C1"][k] - M["C2"][k] for k in ks]; lo, hi = boot(d)
    print(f"  {t:18s} n={len(ks):3d} {100*mean(d):+.1f} [{100*lo:+.1f},{100*hi:+.1f}]")
