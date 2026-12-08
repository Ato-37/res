"""Stage 4 analysis, as frozen in experiments/2026-12-08_pathway_reg_run_log.md before stage 3.
Usage: python3 scripts/mtf_v2/analyze_pathway_reg_test.py --dir results/pathway_reg --tag 20261208 --out results/pathway_reg/summary_20261208.json
Needs <dir>/{test,transfer}_{base,C0..C4}_<tag>/{log.jsonl,manifest.json}."""
import argparse, json, math, random, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathway_reg_lib import load_config, train_monitor_split, test_items, sha256_file

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results/pathway_reg"); ap.add_argument("--tag", default="20261208"); ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out): raise SystemExit("exists " + a.out)
MODELS = ["base", "C0", "C1", "C2", "C3", "C4"]
cfg = load_config("scripts/mtf_v2/configs/pathway_reg_v2.json"); split = json.load(open(cfg["split"]))
train, _ = train_monitor_split(split, cfg["tasks"], cfg["monitor_salt"], cfg["monitor_hex_digits"])
perf = lambda v: "".join(re.match(r"(S\d+)C\d+(P\d+R\d+A\d+)", v).groups())
train_perf = {perf(v) for t, v in train if t == "Action Antonym"}

def load(part, m):
    d = f"{a.dir}/{part}_{m}_{a.tag}"
    rows = [json.loads(l) for l in open(f"{d}/log.jsonl")]
    out = {(r["task"], r["video"]): r for r in rows}
    assert len(out) == len(rows), (d, "duplicates")
    return out, sha256_file(f"{d}/log.jsonl")

test = {}; shas = {}
want = sorted(test_items(split, cfg["tasks"]))
for m in MODELS:
    test[m], shas["test_" + m] = load("test", m); assert sorted(test[m]) == want, (m, "test items mismatch")
transfer = {}
for m in MODELS:
    transfer[m], shas["transfer_" + m] = load("transfer", m)
    assert sorted(transfer[m]) == sorted(transfer["base"])

mean = lambda x: sum(x) / len(x)
def boot(d, clusters=None, reps=20000, seed=0):
    groups = {}
    for i, x in enumerate(d): groups.setdefault(clusters[i] if clusters else i, []).append(x)
    g = [(sum(v), len(v)) for v in groups.values()]; rr = random.Random(seed); n = len(g); s = []
    for _ in range(reps):
        tot = cnt = 0
        for _ in range(n):
            t, c = g[rr.randrange(n)]; tot += t; cnt += c
        s.append(tot / cnt)
    s.sort()
    q = lambda p: s[min(reps - 1, max(0, int(p * reps)))]
    return {"ci95": [q(0.025), q(0.975)], "ci90": [q(0.05), q(0.95)]}

def mcnemar(x, y):
    b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p); n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
    return b, c, p

def compare(A, B, keys, data):
    x = [data[A][k]["normal_correct"] for k in keys]; y = [data[B][k]["normal_correct"] for k in keys]
    d = [int(p) - int(q) for p, q in zip(x, y)]; b, c, p = mcnemar(x, y)
    md = [data[A][k]["normal_margin"] - data[B][k]["normal_margin"] for k in keys]
    return {"n": len(keys), "acc_a": mean(x), "acc_b": mean(y), "diff": mean(d), **boot(d), "only_a": b, "only_b": c, "mcnemar_p": p,
            "margin_diff": mean(md), "margin_diff_ci95": boot(md)["ci95"]}

keys = want
primary = compare("C1", "C2", keys, test)
primary["equivalence_within_3pt"] = -0.03 < primary["ci90"][0] and primary["ci90"][1] < 0.03
secondary = {n: compare(x, y, keys, test) for n, (x, y) in {"C1-C0": ("C1", "C0"), "C3-C4": ("C3", "C4"), "C0-base": ("C0", "base")}.items()}
order = sorted(secondary, key=lambda n: secondary[n]["mcnemar_p"]); running = 0.0
for i, n in enumerate(order):
    running = max(running, min(1.0, secondary[n]["mcnemar_p"] * (len(order) - i))); secondary[n]["holm_p"] = running

def summary(data, ks):
    return {m: {"n": len(ks), "acc": mean([data[m][k]["normal_correct"] for k in ks]), "margin": mean([data[m][k]["normal_margin"] for k in ks])} for m in MODELS}

tasks = sorted({t for t, _ in keys})
aa = [k for k in keys if k[0] == "Action Antonym"]
desc = {"overall": summary(test, keys), "by_task": {t: summary(test, [k for k in keys if k[0] == t]) for t in tasks},
        "aa_same_performance_in_train": summary(test, [k for k in aa if perf(k[1]) in train_perf]),
        "aa_not_in_train": summary(test, [k for k in aa if perf(k[1]) not in train_perf]),
        "mean_abs_margin_shift_under_block": {m: {c: mean([abs(test[m][k][c + "_margin"] - test[m][k]["normal_margin"]) for k in keys]) for c in ["C1", "C2", "C3", "C4"]} for m in MODELS},
        "C1-C2_cluster_by_performance_ci95": boot([int(test["C1"][k]["normal_correct"]) - int(test["C2"][k]["normal_correct"]) for k in keys],
                                                  [perf(k[1]) if k[0] == "Action Antonym" else k[1] for k in keys])["ci95"]}
tk = sorted(transfer["base"])
tr = {"overall": summary(transfer, tk), "by_task": {t: summary(transfer, [k for k in tk if k[0] == t]) for t in sorted({t for t, _ in tk})},
      "vs_base": {m: compare(m, "base", tk, transfer) for m in MODELS[1:]}, "C1-C2": compare("C1", "C2", tk, transfer)}
res = {"primary_C1_minus_C2": primary, "secondary": secondary, "descriptive": desc, "transfer_untrained_tasks": tr,
       "log_sha256": shas, "analysis_sha256": sha256_file(__file__)}
json.dump(res, open(a.out, "x"), indent=1)
print(json.dumps({"primary": primary, "secondary": {k: {x: v[x] for x in ["diff", "ci95", "holm_p"]} for k, v in secondary.items()},
                  "test_acc": {m: round(v["acc"], 4) for m, v in desc["overall"].items()},
                  "transfer_acc": {m: round(v["acc"], 4) for m, v in tr["overall"].items()}}, indent=1))
