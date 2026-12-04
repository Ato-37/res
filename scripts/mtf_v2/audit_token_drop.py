#!/usr/bin/env python3
"""Independently audit a merged token-drop JSONL and write safe aggregate JSON.

Usage: python audit_token_drop.py --input <merged.jsonl> --output <audit.json>
Optionally pass --split-file to verify the frozen split hash. Video IDs and
absolute paths are never written. Requires NumPy.
"""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

CONDITIONS = ("standard", "noop", "block_video_keys", "drop_video")
BOOT_REPS = 20_000
BOOT_SEED = 0


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def boot_ci(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("bootstrap values must be finite, nonempty, and one-dimensional")
    rng = np.random.default_rng(BOOT_SEED)
    means = np.empty(BOOT_REPS, dtype=np.float64)
    for start in range(0, BOOT_REPS, 500):
        n = min(500, BOOT_REPS - start)
        idx = rng.integers(0, len(x), size=(n, len(x)))
        means[start:start+n] = x[idx].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975], method="linear")]


def finite_number(x, label):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"invalid finite numeric field: {label}")


def load(path):
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError("input has a partial final line")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(records) < 2 or "meta" not in records[0]:
        raise ValueError("metadata or body rows missing")
    if any("failure" in r or "meta" in r for r in records[1:]):
        raise ValueError("failure or unexpected metadata row in merged input")
    return raw, records[0]["meta"], records[1:]


def audit(input_path, output_path, split_path=None):
    raw, meta, rows = load(input_path)
    if meta.get("n") != 8 or meta.get("skip") != 120 or meta.get("reps") != 3:
        raise ValueError("unexpected frozen cohort size/skip/repetitions")
    if meta.get("task") != "Action Antonym" or meta.get("part") != "dev":
        raise ValueError("unexpected task or split")
    if meta.get("conditions") != list(CONDITIONS):
        raise ValueError("condition list mismatch")
    if meta.get("first_pruned_layer_zero_based") != 20:
        raise ValueError("pruning layer mismatch")
    if meta.get("position_ids") != "original retained positions" or meta.get("cache") is not False:
        raise ValueError("position/cache setting mismatch")
    if meta.get("parity_atol") != 1e9:
        raise ValueError("revised reported-only full-vocabulary bound mismatch")
    if split_path:
        sp = Path(split_path)
        if digest(sp) != meta.get("split_sha256"):
            raise ValueError("split hash mismatch")
    numbers = [r.get("video_number") for r in rows]
    if any(type(n) is not int for n in numbers) or sorted(numbers) != list(range(121, 129)):
        raise ValueError("video-number cohort is incomplete, duplicated, or out of range")
    rows.sort(key=lambda r: r["video_number"])
    for row in rows:
        if set(row.get("conditions", {})) != set(CONDITIONS):
            raise ValueError("condition set mismatch")
        if len(row.get("parity", [])) != 3:
            raise ValueError("repeat parity count mismatch")
        for c in CONDITIONS:
            reps = row["conditions"][c]
            if len(reps) != 3:
                raise ValueError("condition repeat count mismatch")
            for rep in reps:
                for k in ("seconds", "margin", "peak_allocated_mib", "peak_reserved_mib"):
                    finite_number(rep.get(k), k)
                if rep["seconds"] <= 0:
                    raise ValueError("nonpositive elapsed time")
                if not isinstance(rep.get("option_logits"), list) or not rep["option_logits"]:
                    raise ValueError("option logits missing")
                if any(not math.isfinite(float(v)) for v in rep["option_logits"]):
                    raise ValueError("nonfinite option logit")
        for i, p in enumerate(row["parity"]):
            if not isinstance(p, dict) or any(not math.isfinite(float(v)) for v in p.values()):
                raise ValueError("invalid parity record")
            if p.get("noop_max_abs_logit_error", math.inf) > 1e-4:
                raise ValueError("no-op gate failed")
            b = row["conditions"]["block_video_keys"][i]
            d = row["conditions"]["drop_video"][i]
            if b.get("answer_index") != d.get("answer_index"):
                raise ValueError("block/drop answer mismatch")
            if abs(b["margin"] - d["margin"]) > 0.02:
                raise ValueError("block/drop margin gate failed")
            if abs(p.get("block_drop_margin_error", math.inf) - abs(b["margin"] - d["margin"])) >= 1e-10:
                raise ValueError("stored margin parity does not match condition records")

    def med(row, cond, key="seconds"):
        return statistics.median(rep[key] for rep in row["conditions"][cond])

    video_medians = {c: np.asarray([med(r, c) for r in rows], dtype=np.float64) for c in CONDITIONS}
    differences = {c: video_medians[c] - video_medians["standard"] for c in CONDITIONS if c != "standard"}
    maxes = {}
    for c in CONDITIONS:
        for field in ("tokens_before", "tokens_after"):
            vals = [r[field] for r in rows]
            if any(type(v) is not int for v in vals):
                raise ValueError(f"invalid {field}")
            maxes[field] = [min(vals), max(vals)]
    max_noop = max(p["noop_max_abs_logit_error"] for r in rows for p in r["parity"])
    max_margin = max(p["block_drop_margin_error"] for r in rows for p in r["parity"])
    max_fullvocab = max(p["block_drop_max_abs_logit_error"] for r in rows for p in r["parity"])
    correct = {
        c: [sum(r["conditions"][c][i]["answer_index"] == r["gold_index"] for r in rows) for i in range(3)]
        for c in CONDITIONS
    }
    fourway_same = sum(
        len({r["conditions"][c][i]["answer_index"] for c in CONDITIONS}) == 1
        for r in rows for i in range(3)
    )
    answer_matches = {
        "drop_vs_block": sum(r["conditions"]["drop_video"][i]["answer_index"] == r["conditions"]["block_video_keys"][i]["answer_index"] for r in rows for i in range(3)),
        "drop_vs_standard": sum(r["conditions"]["drop_video"][i]["answer_index"] == r["conditions"]["standard"][i]["answer_index"] for r in rows for i in range(3)),
    }
    timing = {
        "mean_of_video_medians_seconds": {c: float(x.mean()) for c, x in video_medians.items()},
        "paired_difference_mean_seconds": {c: float(x.mean()) for c, x in differences.items()},
        "paired_difference_bootstrap95_seconds": {c: boot_ci(x) for c, x in differences.items()},
    }
    std_mean = timing["mean_of_video_medians_seconds"]["standard"]
    drop_mean = timing["mean_of_video_medians_seconds"]["drop_video"]
    timing["drop_time_ratio_to_standard"] = drop_mean / std_mean
    timing["drop_time_reduction_fraction"] = 1 - drop_mean / std_mean
    timing["bootstrap"] = {"replicates": BOOT_REPS, "seed": BOOT_SEED, "interval": "percentile 95%, linear quantile"}

    # The merge header records source shard counts in temporal order. Queue semantics
    # mean earlier video numbers were completed before restart, then skipped on resume.
    shard_counts = [x.get("completed_rows") for x in meta.get("resume_sources", [])]
    if not shard_counts or any(type(n) is not int or n < 0 for n in shard_counts) or sum(shard_counts) != len(rows):
        raise ValueError("resume shard counts do not reconcile with merged rows")
    temporal = {}
    offset = 0
    for shard_index, n in enumerate(shard_counts, start=1):
        group = rows[offset:offset+n]
        offset += n
        if not group:
            continue
        gstd = np.asarray([med(r, "standard") for r in group])
        gdrop = np.asarray([med(r, "drop_video") for r in group])
        gdiff = gdrop - gstd
        temporal[f"acquisition_shard_{shard_index}"] = {
            "n_videos": len(group),
            "video_number_range": [group[0]["video_number"], group[-1]["video_number"]],
            "standard_video_median_seconds_mean": float(gstd.mean()),
            "standard_video_median_seconds_median": float(np.median(gstd)),
            "drop_video_median_seconds_mean": float(gdrop.mean()),
            "drop_video_median_seconds_median": float(np.median(gdrop)),
            "paired_drop_minus_standard_seconds_mean": float(gdiff.mean()),
            "paired_drop_minus_standard_seconds_median": float(np.median(gdiff)),
            "paired_reduction_fraction_mean_descriptive": float(np.mean(1 - gdrop/gstd)),
            "interpretation": "descriptive only; not used for selection or inferential claims"
        }

    # max_memory_allocated is allocator-tracked memory, not physical VRAM.
    peak_alloc = {c: max(med(r, c, "peak_allocated_mib") for r in rows) for c in CONDITIONS}
    result = {
        "audit": {
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "source_line_count": len(rows) + 1,
            "video_ids_emitted": False,
            "absolute_paths_emitted": False,
            "validation": "PASS"
        },
        "design": {
            "task": meta["task"], "part": meta["part"],
            "cohort_zero_based_positions": [meta["skip"], meta["skip"] + meta["n"] - 1],
            "video_number_range_one_based": [rows[0]["video_number"], rows[-1]["video_number"]],
            "n_videos": len(rows), "repeats_per_condition": meta["reps"],
            "conditions": list(CONDITIONS),
            "first_pruned_layer_zero_based": meta["first_pruned_layer_zero_based"],
            "position_ids": meta["position_ids"], "use_cache": meta["cache"],
            "frames": meta["frames"], "pooling": meta["pooling"], "precision": meta["precision"],
            "tokens_before_min_max": maxes["tokens_before"],
            "tokens_after_min_max": maxes["tokens_after"],
            "resume_shard_completed_rows": shard_counts,
            "resume_shard_script_hashes_differ": len({x.get("script_sha256") for x in meta.get("resume_sources", [])}) > 1
        },
        "gates": {
            "failure_rows": 0, "unique_complete_videos": len(rows),
            "noop_max_full_vocab_logit_error": max_noop,
            "block_drop_max_margin_error_nat": max_margin,
            "block_drop_max_full_vocab_logit_error_report_only": max_fullvocab,
            "old_full_vocab_gate_0_05_pass": max_fullvocab <= 0.05,
            "current_parity_atol_report_only": meta["parity_atol"],
            "drop_vs_block_same_answer_repeats": answer_matches["drop_vs_block"],
            "drop_vs_standard_same_answer_repeats": answer_matches["drop_vs_standard"],
            "all_four_conditions_same_answer_repeats": fourway_same,
            "correct_count_by_condition_each_repeat": correct
        },
        "timing": timing,
        "timing_by_resume_shard_descriptive_only": temporal,
        "max_per_video_median_peak_memory_allocated_mib": peak_alloc,
        "memory_metric_limit": "torch.cuda.max_memory_allocated is allocator-tracked, not physical VRAM; do not interpret as hardware VRAM use",
        "limitations": [
            "N=8 exploratory dev timing only; no broad speedup or accuracy claim.",
            "Timing pools acquisition shards; environmental drift across the interruption may affect the comparison.",
            "The historical full-vocabulary <=0.05 screen is reported separately; a post-result criterion revision removed it from the active gate. Current full-vocabulary maximum is not a pass under the historical screen.",
            "Per-resume-shard timing summaries are descriptive only and must not be used for selection or inferential claims."
        ]
    }
    output_path = Path(output_path)
    with output_path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path, help="merged JSONL")
    ap.add_argument("--output", required=True, type=Path, help="new JSON output; must not already exist")
    ap.add_argument("--split-file", type=Path, help="optional frozen split file for hash verification")
    args = ap.parse_args()
    audit(args.input, args.output, args.split_file)
    print("PASS: safe aggregate written; source paths and video IDs omitted")


if __name__ == "__main__":
    main()
