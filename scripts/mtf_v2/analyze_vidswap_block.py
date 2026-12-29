"""Stage-2 analysis (plan: experiments/2026-12-29_video_swap_plan.md). Run only after '== finished'.
Per item: cross-match score under each condition (0/0.5/1). Drop = base - condition. D = drop(top10) - mean(drop(rand0..2)); positive control = drop(q2l_all).
Unit = video (item); percentile bootstrap 95% CI (20000). delta_min = 2 points. Primary: AA+AS pooled; tasks and AS-only reported. Aggregates only."""
import json, os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vidswap import cross_correct
O = os.path.expanduser("~/external/mtf_v2/outputs/vidswap_20261229")
FILES = {"Action Sequence": f"{O}/block_action_sequence.jsonl", "Action Antonym": f"{O}/block_action_antonym.jsonl"}
DM = 2.0
def load(p):
    L = [json.loads(l) for l in open(p) if l.strip()]; meta = L[0]["meta"]; recs = L[1:]
    assert len(recs) == meta["n"] == len({r["video"] for r in recs}), f"incomplete {p}"; return meta, recs
sc = lambda r, c: cross_correct(r[c]["s_ii"], r[c]["s_ij"], r[c]["s_jj"], r[c]["s_ji"])
def boot(v, B=20000, seed=20261229):
    rng = random.Random(seed); n = len(v); ms = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(B)); return sum(v) / n, ms[int(.025 * B)], ms[int(.975 * B) - 1]
rows = {}; out = {"delta_min_pt": DM, "tasks": {}}
for t, p in FILES.items():
    if not os.path.exists(p): continue
    meta, recs = load(p); rows[t] = recs
    # parity with stage 1 (base scores must equal the stage-1 scores)
    assert all(abs(r["base"][k] - r["stage1"][k]) < 0.05 for r in recs for k in ("s_ii", "s_ij", "s_jj", "s_ji")), "base != stage-1 scores"
def analyse(recs):
    rc = [c for c in recs[0] if c.startswith("q2l_rand")]
    base = [sc(r, "base") for r in recs]; res = {"n": len(recs), "base_acc": 100 * sum(base) / len(base)}
    drop = lambda c: [100 * (b - sc(r, c)) for b, r in zip(base, recs)]
    for c in ["q2l_all", "q2l_top10"] + rc: res["drop_" + c] = dict(zip(("mean", "lo", "hi"), boot(drop(c))))
    d = [t - sum(x) / len(rc) for t, x in zip(drop("q2l_top10"), zip(*[drop(c) for c in rc]))]
    res["D"] = dict(zip(("mean", "lo", "hi"), boot(d))); D = res["D"]
    res["pos_control_pass"] = res["drop_q2l_all"]["lo"] >= DM
    res["reading"] = "necessary (lo > +2)" if D["lo"] > DM else "equivalent (CI within +-2)" if (D["lo"] > -DM and D["hi"] < DM) else "undecided"
    return res
for t, r in rows.items(): out["tasks"][t] = analyse(r)
if len(rows) == 2: out["pooled_primary"] = analyse(rows["Action Sequence"] + rows["Action Antonym"])
p = os.path.join(HERE, "../../results/vidswap_stage2_summary_20261229.json"); json.dump(out, open(p, "x"), indent=1)
f = lambda d: f"{d['mean']:+.2f} [{d['lo']:+.2f},{d['hi']:+.2f}]"
for name, r in list(out["tasks"].items()) + ([("POOLED (primary)", out["pooled_primary"])] if "pooled_primary" in out else []):
    print(name, "n", r["n"], "base acc %.1f" % r["base_acc"])
    for c in [k for k in r if k.startswith("drop_")]: print("  ", c, f(r[c]))
    print("   D", f(r["D"]), "| pos control pass:", r["pos_control_pass"], "|", r["reading"])
