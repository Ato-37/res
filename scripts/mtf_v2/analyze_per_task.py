"""Per-task re-aggregation with chance level (2026-12-20). Stage 2 (A, C, E_C) and stage 2b (C_dir, E_norm) pooled dev+test, video = unit, bootstrap 95%.
Per-task sign-flip p, Holm over 5 tasks (exploratory: per-task, not prespecified). Moving Direction is at chance at baseline."""
import json, sys
import numpy as np
from pathlib import Path
S = Path.home() / "external/mtf_v2/outputs/stage2_heads_20261217"; B = Path.home() / "external/mtf_v2/outputs/stage2b_ctrl_20261218"
def load(d):
    R = {}
    for p in ("dev.jsonl", "test.jsonl"):
        for x in (d / p).read_text().splitlines()[1:]:
            r = json.loads(x); R[(r["task"], r["video"])] = r
    return R
R2, R2b = load(S), load(B); keys = sorted(R2); assert set(R2) == set(R2b)
acc = lambda r, c: np.mean([o[c]["pred"] == o["gold"] for o in r["orders"]])
task = np.array([k[0] for k in keys]); nopt = np.array([R2[k]["orders"][0]["n_options"] for k in keys])
A = {c: np.array([acc(R2[k], c) for k in keys]) for c in ("base", "C", "E_C")}; A.update({c: np.array([acc(R2b[k], c) for k in keys]) for c in ("C_dir", "E_norm")})
rng = np.random.default_rng(0)
def ct(d):
    n = len(d); b = np.sort(rng.choice(d, (10000, n)).mean(1)); s = rng.choice([-1, 1], (10000, n)); p = ((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / 10001
    return 100 * d.mean(), 100 * b[250], 100 * b[9750], float(p)
out = {}; rows = []
for g, idx in [(t, task == t) for t in sorted(set(task))] + [("2択3課題", nopt == 2), ("4択2課題", nopt == 4)]:
    ch = float(100 * np.mean(1 / nopt[idx])); o = {"n": int(idx.sum()), "chance": ch, **{c: float(100 * A[c][idx].mean()) for c in A}}
    o["C-A"] = ct((A["C"] - A["base"])[idx]); o["C-E_C"] = ct((A["C"] - A["E_C"])[idx]); o["C-C_dir"] = ct((A["C"] - A["C_dir"])[idx]); out[g] = o; rows.append(g)
tp = sorted(rows[:5], key=lambda t: out[t]["C-A"][3]); run = 0
for i, t in enumerate(tp): run = max(run, min(1, (5 - i) * out[t]["C-A"][3])); out[t]["holm5_C-A"] = run
json.dump(out, open(sys.argv[1], "x"), indent=1)
for g in rows:
    o = out[g]; print(f'{g:16s} n={o["n"]:4d} chance={o["chance"]:.0f} A={o["base"]:.1f} C={o["C"]:.1f} E_C={o["E_C"]:.1f} C_dir={o["C_dir"]:.1f} E_norm={o["E_norm"]:.1f} | C-A {o["C-A"][0]:+.2f} [{o["C-A"][1]:+.2f},{o["C-A"][2]:+.2f}] p={o["C-A"][3]:.4f}' + (f' holm5={o["holm5_C-A"]:.4f}' if "holm5_C-A" in o else "") + f' | C-E_C {o["C-E_C"][0]:+.2f} [{o["C-E_C"][1]:+.2f},{o["C-E_C"][2]:+.2f}]')
