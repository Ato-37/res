"""Stage-1 analysis for the video-swap evaluation (plan: experiments/2026-12-29_video_swap_plan.md). Run only after '== finished'.
Primary: 2x2 cross-match accuracy per task (AA, AS), item = unit (mean over its K negatives), bootstrap 95% CI. Gate 1: CI lower > 0.5 and point >= 0.55. Gate 2: own video beats black, CI lower > 0.5.
Descriptive: one-sided accuracy vs negative videos, vs reversed video; ST one-sided vs black/rev. Aggregates only."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vidswap import cross_correct, one_sided, boot_ci
R = os.path.expanduser("~/external/mtf_v2/outputs/vidswap_20261229/run.jsonl")
L = [json.loads(l) for l in open(R) if l.strip()]; meta = L[0]["meta"]; recs = L[1:]
assert len(recs) == meta["n"] == len({(r["task"], r["video"]) for r in recs}), "incomplete/duplicated"
out = {"meta": {"n": meta["n"], "K": meta["K"], "seed": meta["seed"], "script_sha256": meta["script_sha256"]}, "tasks": {}}
mean = lambda v: sum(v) / len(v)
for t in ("Action Antonym", "Action Sequence", "Scene Transition"):
    rs = [r for r in recs if r["task"] == t]; res = {"n": len(rs)}
    if t != "Scene Transition":
        cross = [mean([cross_correct(r["s_ii"], n["s_ij"], n["s_jj"], n["s_ji"]) for n in r["negs"]]) for r in rs if r["negs"]]
        one = [mean([one_sided(r["s_ii"], n["s_ij"]) for n in r["negs"]]) for r in rs if r["negs"]]
        res["n_with_neg"] = len(cross); res["cross"] = dict(zip(("mean", "lo", "hi"), boot_ci(cross))); res["one_sided_vs_other_video"] = dict(zip(("mean", "lo", "hi"), boot_ci(one)))
    for name, key in (("vs_black", "s_black"), ("vs_rev", "s_rev")):
        v = [one_sided(r["s_ii"], r[key]) for r in rs]; res[name] = dict(zip(("mean", "lo", "hi"), boot_ci(v)))
    if t != "Scene Transition":
        res["gate1"] = bool(res["cross"]["lo"] > 0.5 and res["cross"]["mean"] >= 0.55); res["gate2"] = bool(res["vs_black"]["lo"] > 0.5); res["pass"] = res["gate1"] and res["gate2"]
    out["tasks"][t] = res
out["n_pass"] = sum(r.get("pass", False) for r in out["tasks"].values())
p = os.path.join(HERE, "../../results/vidswap_stage1_summary_20261229.json"); json.dump(out, open(p, "x"), indent=1)
f = lambda d: f"{d['mean']:.3f} [{d['lo']:.3f},{d['hi']:.3f}]"
for t, r in out["tasks"].items():
    print(t, "n", r["n"])
    for k in ("cross", "one_sided_vs_other_video", "vs_black", "vs_rev"):
        if k in r: print("  ", k, f(r[k]))
    if "pass" in r: print("   gate1", r["gate1"], "gate2", r["gate2"], "pass", r["pass"])
print("n_pass", out["n_pass"])
