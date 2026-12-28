"""Stage-1 gate analysis (plan: experiments/2026-12-28_open_ended_accuracy_plan.md). Run only after '== finished'.
Gates per task: (1) normal match rate >= 0.70; (2) black matched accuracy <= chance + 0.10 (chance = 1/n_cands). Descriptive: normal-black, rev, macro-F1 (MD, OC).
Outputs aggregate numbers only (no generation text)."""
import json, os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from open_ended_match import prep
R = os.path.expanduser("~/external/mtf_v2/outputs/oe_gen_20261228/run.jsonl")
J = os.path.expanduser("~/external/tvbench_root/json")
FN = {"Action Antonym": "action_antonym", "Action Sequence": "action_sequence", "Scene Transition": "scene_transition", "Moving Direction": "moving_direction", "Object Count": "object_count"}
L = [json.loads(l) for l in open(R) if l.strip()]; meta = L[0]["meta"]; recs = L[1:]
assert len(recs) == meta["n"] == len({(r["task"], r["video"]) for r in recs}), "incomplete/duplicated"
gold_cls = {}
for t, f in FN.items():
    seen = set()
    for d in json.load(open(f"{J}/{f}.json")):
        if d["video"] in seen: continue
        seen.add(d["video"]); gold_cls[(t, d["video"])] = prep(t, d)[0]
rng = random.Random(20261228)
def boot(vals, fn, B=20000):
    n = len(vals); s = sorted(fn([vals[rng.randrange(n)] for _ in range(n)]) for _ in range(B)); return s[int(.025 * B)], s[int(.975 * B)]
def macro_f1(pairs):  # pairs of (gold_class, pred_class|None)
    cl = sorted({g for g, _ in pairs}); f = []
    for c in cl:
        tp = sum(g == c and p == c for g, p in pairs); fp = sum(g != c and p == c for g, p in pairs); fn = sum(g == c and p != c for g, p in pairs)
        f.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f)
out = {"meta": {"n": meta["n"], "run_sha256_script": meta["script_sha256"]}, "tasks": {}}
for t in FN:
    rs = [r for r in recs if r["task"] == t]; n = len(rs); chance = 1 / rs[0]["n_cands"]; res = {"n": n, "chance": chance}
    for c in ("normal", "black", "rev"):
        lab = [r[c]["label"] for r in rs]; g = lab.count("gold"); fo = lab.count("foil")
        strict = [l == "gold" for l in lab]; mr = [l != "other" for l in lab]
        res[c] = {"match_rate": sum(mr) / n, "strict_acc": g / n, "matched_acc": g / (g + fo) if g + fo else None,
                  "matched_acc_ci": boot([l for l in lab if l != "other"], lambda v: sum(x == "gold" for x in v) / len(v)) if g + fo else None,
                  "n_gold": g, "n_foil": fo, "n_other": lab.count("other")}
        if t in ("Moving Direction", "Object Count"):
            pr = []
            for r in rs:
                cands = None
                pr.append((gold_cls[(t, r["video"])], None))
            res[c]["_f1_pending"] = True
    out["tasks"][t] = res
# macro-F1 needs predicted class text: reconstruct via candidate list from json (idx -> text)
for t in ("Moving Direction", "Object Count"):
    cmap = {}
    seen = set()
    for d in json.load(open(f"{J}/{FN[t]}.json")):
        if d["video"] in seen: continue
        seen.add(d["video"]); cmap[d["video"]] = prep(t, d)[1]
    for c in ("normal", "black", "rev"):
        pairs = [(gold_cls[(t, r["video"])], cmap[r["video"]][r[c]["idx"]] if r[c]["idx"] is not None else None) for r in recs if r["task"] == t]
        out["tasks"][t][c]["macro_f1"] = macro_f1(pairs); out["tasks"][t][c].pop("_f1_pending", None)
for t, res in out["tasks"].items():
    g1 = res["normal"]["match_rate"] >= 0.70; ma = res["black"]["matched_acc"]; g2 = ma is not None and ma <= res["chance"] + 0.10
    res["gate1_match_rate_ge_0.70"] = g1; res["gate2_black_le_chance+0.10"] = g2; res["pass"] = bool(g1 and g2)
out["n_pass"] = sum(r["pass"] for r in out["tasks"].values()); out["stage2"] = out["n_pass"] >= 3
os.makedirs(os.path.join(HERE, "../../results"), exist_ok=True)
p = os.path.join(HERE, "../../results/oe_gen_stage1_summary_20261228.json"); json.dump(out, open(p, "x"), indent=1, ensure_ascii=False)
for t, r in out["tasks"].items():
    print(f"{t}: n={r['n']} chance={r['chance']:.2f}")
    for c in ("normal", "black", "rev"):
        x = r[c]; f = x.get("macro_f1"); print(f"  {c}: match {x['match_rate']:.3f} strict {x['strict_acc']:.3f} matched {x['matched_acc'] if x['matched_acc'] is None else round(x['matched_acc'],3)} gold/foil/other {x['n_gold']}/{x['n_foil']}/{x['n_other']}" + (f" F1 {f:.3f}" if f is not None else ""))
    print(f"  gate1 {r['gate1_match_rate_ge_0.70']} gate2 {r['gate2_black_le_chance+0.10']} -> pass {r['pass']}")
print("n_pass", out["n_pass"], "stage2", out["stage2"])
