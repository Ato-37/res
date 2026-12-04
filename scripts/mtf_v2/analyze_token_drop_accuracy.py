#!/usr/bin/env python3
"""Analysis fixed before running: experiments/2026-12-05_token_drop_accuracy_plan.md.

Usage: analyze_token_drop_accuracy.py --new_dir DIR --old_dir <heldout dir> --out FILE.json
"""
import argparse, glob, hashlib, json, pathlib, re
import numpy as np
from scipy import stats
from analyze_frozen_heldout import video_boot_ci
from token_accuracy_validation import load_complete, digest, numerical_consistency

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
    split_path = repo / "scripts/mtf_v2/tvbench_split_v1.json"
    model_dir = pathlib.Path.home() / "external/models/LLaVA-NeXT-7B-Video-FT"
    model_code = pathlib.Path.home() / "external/map-the-flow-fast/tasks/eval/model_utils.py"
    hashes = {"model_config_sha256": digest(model_dir / "config.json"),
              "model_index_sha256": digest(model_dir / "model.safetensors.index.json"),
              "model_utils_sha256": digest(model_code)}
    reference_path = repo / "results/mtf_heldout_primary_20261204.json"
    reference_sha = "58ef0d4166fa2e95aa1847a5da753f7f87bf6316087066b32f8ddeeb63395309"
    if digest(reference_path) != reference_sha:
        raise ValueError("Frozen primary-reference aggregate changed")
    reference = json.loads(reference_path.read_text())
    old_hashes = {f["name"]: f["sha256"] for label in ("q2l-AA", "q2l-ST") for f in reference["provenance"][label]["files"]}
    complete = load_complete(a.new_dir, a.old_dir, split_path, hashes, digest(pathlib.Path(__file__).with_name("flow_token_drop_accuracy.py")), old_hashes)
    out = {"schema": "token_drop_accuracy_v2_validated", "equivalence_margin": MARGIN, "files": [], "tasks": {},
           "runtime_model_provenance": complete["AA"]["runtime_model_provenance"],
           "frozen_reference_aggregate_sha256": reference_sha,
           "runner_sha256": digest(pathlib.Path(__file__).with_name("flow_token_drop_accuracy.py")),
           "old_reference_files": [f for d in complete.values() for f in d["old_files"]],
           "split_sha256": digest(split_path), "analysis_script_sha256": digest(pathlib.Path(__file__)),
           "validation": "all 220 frozen test videos complete; exact metadata/schema/finite outputs; no duplicates; old references complete"}
    pooled = []
    for short, task in (("AA", "Action Antonym"), ("ST", "Scene Transition")):
        rows, old = complete[short]["new"], complete[short]["old"]
        out["files"] += complete[short]["files"]
        parity = max(abs(r["conditions"]["standard"]["margin"] - old[v]["base_margin"]) for v, r in rows.items())
        if parity > PARITY_ATOL:
            raise SystemExit(f"{short}: standard margin parity failure {parity}")
        body = [rows[v] for v in sorted(rows)]
        pooled += body
        task_result = accuracy(body)
        task_result.pop("mcnemar_exact_p")  # Task breakdown was fixed as descriptive, not extra tests.
        out["tasks"][short] = dict(task_result, analysis_role="descriptive_only", max_standard_parity_abs_error=float(parity))
    out["pooled"] = accuracy(pooled)
    lo, hi = out["pooled"]["bootstrap90"]
    out["pooled"]["equivalent_within_margin"] = bool(lo > -MARGIN and hi < MARGIN)
    # numerical check: removal must reproduce blocking the same keys
    out["drop_vs_block"] = numerical_consistency(pooled)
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
