"""Lens analysis (protocol experiments/2026-12-19_lens_protocol.md). Per layer, per task and per option-count group (2 vs 4), video = unit (mean over option orders), bootstrap 95%.
T = m_fwd - m_rev ; I_C = m_C - m_fwd ; I_E = m_E_C - m_fwd ; P_C, P_E = projection of the injected change on tau/|tau|^2 (1.0 = one full fwd-rev gap)."""
import argparse, json
import numpy as np
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--run", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--expect", type=int, default=150); a = ap.parse_args()
L = a.run.read_text().splitlines(); R = [json.loads(x) for x in L[1:]]; assert len(R) == a.expect and len({(r["task"], r["video"]) for r in R}) == len(R)
def per_video(key):  # [video, layer], mean over orders
    return np.array([np.mean([np.array(o[key[0]]) - (np.array(o[key[1]]) if key[1] else 0) for o in r["orders"]], axis=0) for r in R])
Q = {"T": per_video(("m_fwd", "m_rev")), "I_C": per_video(("m_C", "m_fwd")), "I_E": per_video(("m_E_C", "m_fwd")), "P_C": per_video(("proj_C", None)), "P_E": per_video(("proj_E_C", None))}
task = np.array([r["task"] for r in R]); nopt = np.array([r["orders"][0]["n_options"] for r in R]); rng = np.random.default_rng(0)
def ci(M):  # M [n, layers]
    n = len(M); b = np.sort(np.array([M[rng.integers(0, n, n)].mean(0) for _ in range(2000)]), axis=0); return M.mean(0), b[50], b[1949]
groups = {t: task == t for t in sorted(set(task))}; groups.update({"2choice": nopt == 2, "4choice": nopt == 4}); out = {"n": len(R), "layers": 32, "groups": {}}
for g, idx in groups.items():
    out["groups"][g] = {"n": int(idx.sum()), "chance_pct": float(100 / nopt[idx][0]) if len(set(nopt[idx])) == 1 else None}
    for q, M in Q.items():
        m, lo, hi = ci(M[idx]); out["groups"][g][q] = {"mean": m.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
with a.out.open("x") as f: json.dump(out, f)
for g, v in out["groups"].items():
    print(g, "n", v["n"], "chance", v["chance_pct"])
    for q in Q: print("  ", q, {l: round(v[q]["mean"][l], 2) for l in (14, 17, 20, 24, 28, 31)}, "CI@24", [round(v[q]["lo"][24], 2), round(v[q]["hi"][24], 2)])
