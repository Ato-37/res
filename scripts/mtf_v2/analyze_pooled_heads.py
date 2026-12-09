"""Test analysis for the pooled heads P10 vs the frozen AA10 (protocol: experiments/2026-12-09_pooled_heads_protocol.md).
Metric: share of videos whose answer (top-1 token) equals the normal answer. Per task, paired by video.
Primary (MD): restore_P10 vs restore_AA10, exact one-sided McNemar (P10 better), support = p<.05 and diff >= +5 pp.
Secondary (AA, ST, AS, OC): non-inferiority, paired bootstrap (10000, seed 0) one-sided 95% lower bound of (P10-AA10) > -5 pp, Holm over the 4.
Also: parity of normal/full/AA10 between this run and the earlier outputs (must be identical for every video), P10 vs mean of the 10 random sets (descriptive).
Usage: analyze_pooled_heads.py --new DIR --old_ft DIR_format_compare --old_mt DIR_more_tasks --out OUT.json"""
import argparse, json, glob, os
import numpy as np
from scipy.stats import binomtest

ap = argparse.ArgumentParser(); ap.add_argument("--new", required=True); ap.add_argument("--old_ft", required=True); ap.add_argument("--old_mt", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
OLD = {"AA": ["test_AA.jsonl"], "ST": ["test_ST.jsonl"], "AS": ["test_AS.jsonl"], "MD": ["test_MD.jsonl", "test_MD_resume_20261209.jsonl"], "OC": ["test_OC.jsonl", "test_OC_resume_20261209.jsonl"]}
def rows(files, d):
    out = {}
    for f in files:
        for line in open(os.path.join(d, f)).read().splitlines()[1:]:
            if line.strip():
                r = json.loads(line); assert r["video"] not in out; out[r["video"]] = r["fmt"]["mc"]
    return out
DELTA = 5.0; res = {}
for K in ("MD", "AA", "AS", "OC", "ST"):
    new = rows([f"test_{K}_P10_20261209.jsonl"], a.new); old = rows(OLD[K], a.old_mt if K in ("AS", "MD", "OC") else a.old_ft)
    vids = sorted(new); assert set(vids) <= set(old) and len(vids) == len(old), (K, len(vids), len(old))
    par = {"normal": all(new[v]["normal"]["top1"] == old[v]["normal"]["top1"] for v in vids), "full": all(new[v]["cells"]["q2l"]["full"]["top1"] == old[v]["cells"]["q2l"]["full"]["top1"] for v in vids),
           "AA10": all(new[v]["cells"]["q2l"]["restore_top10"]["top1"] == old[v]["cells"]["q2l"]["restore_top10"]["top1"] for v in vids)}
    nt = lambda v: old[v]["normal"]["top1"]
    P = np.array([new[v]["cells"]["q2l"]["restore_P10"]["top1"] == nt(v) for v in vids]); A = np.array([old[v]["cells"]["q2l"]["restore_top10"]["top1"] == nt(v) for v in vids])
    F = np.array([old[v]["cells"]["q2l"]["full"]["top1"] == nt(v) for v in vids])
    R = np.mean([[old[v]["cells"]["q2l"][f"restore_lm{i}"]["top1"] == nt(v) for v in vids] for i in range(10)])
    n = len(vids); b = int((P & ~A).sum()); c = int((~P & A).sum())
    rng = np.random.default_rng(0); idx = rng.integers(0, n, (10000, n)); diffs = 100 * (P[idx].mean(1) - A[idx].mean(1)); lo = float(np.quantile(diffs, .05))
    res[K] = {"n": n, "parity": par, "pct_full": 100 * F.mean(), "pct_random10_mean": 100 * R, "pct_AA10": 100 * A.mean(), "pct_P10": 100 * P.mean(), "diff_pp": 100 * (P.mean() - A.mean()),
              "P10_only": b, "AA10_only": c, "mcnemar_one_sided_p_P10_better": float(binomtest(b, b + c, .5, alternative="greater").pvalue) if b + c else 1.0, "noninf_lower95_pp": lo, "noninf_boot_p": float((diffs <= -DELTA).mean())}
sec = sorted([k for k in res if k != "MD"], key=lambda k: res[k]["noninf_boot_p"]); holm = {}; ok = True
for i, k in enumerate(sec):  # Holm step-down over the 4 non-inferiority tests (alpha .05)
    ok = ok and res[k]["noninf_boot_p"] < .05 / (len(sec) - i); holm[k] = bool(ok)
res["primary_MD_supported"] = bool(res["MD"]["mcnemar_one_sided_p_P10_better"] < .05 and res["MD"]["diff_pp"] >= DELTA)
res["noninferior_holm"] = holm
res["parity_all_ok"] = all(all(res[k]["parity"].values()) for k in ("MD", "AA", "AS", "OC", "ST"))
json.dump(res, open(a.out, "x"), indent=1); print(json.dumps(res, indent=1))
