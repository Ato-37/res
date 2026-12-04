#!/usr/bin/env python3
"""Analysis fixed before running: experiments/2026-12-05_token_drop_accuracy_plan.md.

Usage: analyze_token_drop_accuracy.py --new_dir DIR --old_dir <heldout dir> --out FILE.json
"""
import argparse, glob, hashlib, json, pathlib, re
import numpy as np
from scipy import stats
from analyze_frozen_heldout import TEST_NAMES, read_jsonl, video_boot_ci

MARGIN = 0.05
PARITY_ATOL = 0.01


def boot(x, q, reps=20000):
    rng = np.random.default_rng(0)
    means = np.concatenate([x[rng.integers(0, len(x), (500, len(x)))].mean(1) for _ in range(reps // 500)])
    return [float(v) for v in np.quantile(means, q)]


def accuracy(rows):
    ok = lambda r, c: int(r["conditions"][c]["answer_index"] == r["gold_index"])
    s = np.array([ok(r, "standard") for r in rows])
    d = np.array([ok(r, "drop_video") for r in rows])
    x = (d - s).astype(float)
    gained, lost = int(((d == 1) & (s == 0)).sum()), int(((d == 0) & (s == 1)).sum())
    ans = lambda r, c: r["conditions"][c]["answer_index"]
    return {"n": len(rows), "correct_standard": int(s.sum()), "correct_drop": int(d.sum()),
            "difference_drop_minus_standard": float(x.mean()), "bootstrap90": boot(x, [.05, .95]), "bootstrap95": boot(x, [.025, .975]),
            "gained": gained, "lost": lost,
            "mcnemar_exact_p": float(stats.binomtest(gained, gained + lost, .5).pvalue) if gained + lost else 1.0,
            "same_answer_drop_vs_standard": int(sum(ans(r, "drop_video") == ans(r, "standard") for r in rows))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new_dir", type=pathlib.Path, required=True)
    ap.add_argument("--old_dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    repo = pathlib.Path(__file__).resolve().parents[2]
    split = json.loads((repo / "scripts/mtf_v2/tvbench_split_v1.json").read_text())["tasks"]
    out = {"schema": "token_drop_accuracy_v1", "equivalence_margin": MARGIN, "files": [], "tasks": {}}
    pooled = []
    for short, task, label in (("AA", "Action Antonym", "q2l-AA"), ("ST", "Scene Transition", "q2l-ST")):
        rows = {}
        for f in sorted(glob.glob(str(a.new_dir / f"drop_{short}_*.jsonl"))):
            meta, body = read_jsonl(pathlib.Path(f))
            if meta["task"] != task or meta["part"] != "test" or meta["skip"] != 0:
                raise SystemExit("metadata mismatch")
            out["files"].append({"name": pathlib.Path(f).name, "sha256": hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()})
            for r in body:
                if r["video"] in rows:
                    raise SystemExit("duplicate video")
                rows[r["video"]] = r
        if set(rows) != set(split[task]["test"]):
            raise SystemExit(f"{short}: incomplete cohort {len(rows)}/{len(split[task]['test'])}")
        old = {r["video"]: r for name in TEST_NAMES[label] for r in read_jsonl(a.old_dir / name)[1]}
        parity = max(abs(r["conditions"]["standard"]["margin"] - old[v]["base_margin"]) for v, r in rows.items())
        if parity > PARITY_ATOL:
            raise SystemExit(f"{short}: standard margin parity failure {parity}")
        body = [rows[v] for v in sorted(rows)]
        pooled += body
        out["tasks"][short] = dict(accuracy(body), max_standard_parity_abs_error=float(parity))
    out["pooled"] = accuracy(pooled)
    lo, hi = out["pooled"]["bootstrap90"]
    out["pooled"]["equivalent_within_margin"] = bool(lo > -MARGIN and hi < MARGIN)
    # numerical check: removal must reproduce blocking the same keys
    optdiff = [max(abs(x - y) for x, y in zip(r["conditions"]["drop_video"]["option_logits"], r["conditions"]["block_video_keys"]["option_logits"])) for r in pooled]
    out["drop_vs_block"] = {"answers_differ": int(sum(r["conditions"]["drop_video"]["answer_index"] != r["conditions"]["block_video_keys"]["answer_index"] for r in pooled)),
                            "max_option_logit_diff": float(max(optdiff)), "n_over_0.02": int(sum(v > 0.02 for v in optdiff))}
    shift = np.array([abs(r["conditions"]["drop_video"]["margin"] - r["conditions"]["standard"]["margin"]) for r in pooled])
    out["abs_margin_shift_nat"] = {"mean": float(shift.mean()), "median": float(np.median(shift)), "p95": float(np.quantile(shift, .95)), "share_over_0.3": float((shift > .3).mean())}
    sec = {c: np.array([r["conditions"][c]["seconds"] for r in pooled]) for c in ("standard", "block_video_keys", "drop_video")}
    out["time"] = {"mean_seconds": {c: float(v.mean()) for c, v in sec.items()}, "median_seconds": {c: float(np.median(v)) for c, v in sec.items()},
                   "drop_minus_standard_mean": float((sec["drop_video"] - sec["standard"]).mean()),
                   "drop_minus_standard_bootstrap95": video_boot_ci(sec["drop_video"] - sec["standard"]),
                   "median_paired_ratio_drop_over_standard": float(np.median(sec["drop_video"] / sec["standard"]))}
    out["max_peak_allocated_mib"] = {c: float(max(r["conditions"][c]["peak_allocated_mib"] for r in pooled)) for c in sec}
    with a.out.open("x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
