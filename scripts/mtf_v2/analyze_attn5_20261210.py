"""Cross-task summary of the attention-target run (experiments/2026-12-10_attention_targets_5tasks_plan.md).
Same quantities as slide 15: last-position attention share per segment, 10 selected q2l heads vs the other heads of the same layers.
Usage: --attn_dir DIR --outputs DIR --out NEW.json"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--attn_dir", type=Path, required=True); ap.add_argument("--outputs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
here = Path(__file__).resolve().parent
TASKS = ["Action Antonym", "Scene Transition", "Action Sequence", "Moving Direction", "Object Count"]
SEG = {"option": "option", "stem": "stem", "letter": "letter", "frames": "frame", "other_q": "other_q", "pre": "pre", "after": "after"}
res = {"tasks": {}, "inputs": {}}
def seg(d, pre): return sum(v for k, v in d.items() if k == pre or (k.startswith(pre) and k[len(pre):].isdigit()))
recs_by = {}
for t in TASKS:
    f = a.attn_dir / f"attn_{t.replace(' ', '_')}.jsonl"
    L = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    meta, recs = L[0]["meta"], [r for r in L[1:] if "video" in r]
    assert meta["task"] == t and sorted(r["video"] for r in recs) == json.loads((here / "attn_cohorts_20261210" / f"{t.replace(' ', '_')}.json").read_text()), t
    top = [f"{l},{h}" for l, h in meta["top"]]; layers = {int(k.split(",")[0]) for k in top}
    others = [k for k in recs[0]["heads"] if int(k.split(",")[0]) in layers and k not in top]
    share = lambda r, h, s: seg(r["heads"][h], SEG[s])
    mean = lambda hs, s, rr: 100 * float(np.mean([[share(r, h, s) for h in hs] for r in rr]))
    ntok = {s: float(np.mean([seg(r["n_tokens"], SEG[s]) for r in recs])) for s in SEG}
    res["tasks"][t] = {"n": len(recs), "n_options": recs[0]["n_options"], "n_tokens": ntok,
        "top10": {s: mean(top, s, recs) for s in SEG}, "others": {s: mean(others, s, recs) for s in SEG},
        "per_head": {h: {s: mean([h], s, recs) for s in SEG} for h in top}}
    res["inputs"][t] = hashlib.sha256(f.read_bytes()).hexdigest(); recs_by[t] = (recs, top, mean)
# exploratory: Moving Direction, split by whether restoring the 10 heads reproduced the normal answer
src = (here / "build_dec10_balanced_figure.py").read_text(); O = a.outputs
ns = {"O": O, "H": O / "heldout_20261203", "M": O / "more_tasks_20261208", "X": O / "extra_cohort_20261210", "p": None}
exec(src[src.index("SRC = {"):src.index("if a.skip_st")], ns)
_, fmt, files = ns["SRC"]["Moving Direction"]; pool = {}
for f in files["q2l"]:
    for line in f.read_text().splitlines()[1:]:
        if line.strip(): r = json.loads(line); pool[r["video"]] = r
ok = (lambda r: (r["base_margin"] > 0) == (r["base_margin"] + r["d"]["restore_top10"] > 0)) if fmt == "knock" else (lambda r: r["fmt"]["mc"]["cells"]["q2l"]["restore_top10"]["top1"] == r["fmt"]["mc"]["normal"]["top1"])
recs, top, mean = recs_by["Moving Direction"]; res["md_split"] = {}
for name, want in (("restored", True), ("not_restored", False)):
    rr = [r for r in recs if ok(pool[r["video"]]) == want]
    res["md_split"][name] = {"n": len(rr), **{s: mean(top, s, rr) for s in SEG}}
with open(a.out, "x") as f: json.dump(res, f, indent=1)
for t, v in res["tasks"].items():
    print(f"{t:17s} n={v['n']} | top10 " + " ".join(f"{s}={v['top10'][s]:.1f}" for s in SEG) + f" | others option={v['others']['option']:.1f} stem={v['others']['stem']:.1f} | tok option={v['n_tokens']['option']:.1f} stem={v['n_tokens']['stem']:.1f}")
    print("   per head option/stem:", " ".join(f"{v['per_head'][h]['option']:.0f}/{v['per_head'][h]['stem']:.0f}" for h in v["per_head"]))
print("MD split", json.dumps({k: {s: round(x, 1) for s, x in v.items()} for k, v in res["md_split"].items()}))
