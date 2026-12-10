"""Progress of the greedy head selection: steps done, chosen heads, ETA from the recent rate. Usage: greedy_progress.py"""
import json, os, time
p = os.path.expanduser("~/external/mtf_v2/outputs/aa_reselect_20261210/greedy_AA_q2l.jsonl")
st = os.path.expanduser("~/external/mtf_v2/outputs/aa_reselect_20261210/progress_state.json")
L = [json.loads(x) for x in open(p) if x.strip()]
n = len({(r["step"], r["video"], tuple(r["cand"])) for r in L if "cand" in r}); total = 60 * sum(range(11, 21))
chosen = {r["chosen"]["step"]: r["chosen"] for r in L if "chosen" in r}
now = time.time(); prev = json.load(open(st)) if os.path.exists(st) else None
rate = (n - prev["n"]) / (now - prev["t"]) if prev and now - prev["t"] > 60 and n > prev["n"] else None
json.dump({"n": n, "t": now}, open(st, "w"))
print(time.strftime("%H:%M"), f"evaluations {n}/{total} ({100*n/total:.0f}%), steps done {len(chosen)}/10")
print("chosen:", " ".join(f"{c['head'][0]}-{c['head'][1]}({c['score']:.3f})" for _, c in sorted(chosen.items())))
if rate: print(f"rate {rate*60:.1f}/min, ETA", time.strftime("%H:%M", time.localtime(now + (total - n) / rate)))
elif prev: print("no progress since last check" if n == prev["n"] else "rate: too soon to estimate")
