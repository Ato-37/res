#!/usr/bin/env python3
"""Independent safe audit of the q2l Action Antonym dev head-count sweep.

Usage:
  python audit_head_count_dec05.py --old OLD.jsonl --new SWEEP.jsonl \
      --split tvbench_split_v1.json --selection loo_select_AA_q2l.json \
      --summary summary.json --out audit.json

Reads row IDs only for exact cohort/duplicate checks. The output contains only
aggregate counts, hashes, and validation flags; it omits IDs, hostnames, and paths.
The sweep must be complete (156 rows). This script does not inspect live output
unless invoked by the caller.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

RESTORE_OLD = (1, 2, 3, 5, 10)
RESTORE_NEW = (4, 5, 6, 7, 8, 9, 10)
RANDOM_KEYS = tuple(f"restore_lm{i}" for i in range(10))
BLOCK_RANDOM_KEYS = tuple(f"block_lm{i}" for i in range(10))
SHARED_KEYS = ("full", "restore_top5", "restore_top10")
EXPECTED_PAIR = "q2l:Action Antonym"
EXPECTED_SPLIT_SHA256 = "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    raw = path.read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("JSONL is empty or has a partial final line")
    parsed = []
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            raise ValueError("blank JSONL line")
        try:
            parsed.append(json.loads(line))
        except Exception as exc:
            raise ValueError(f"invalid JSONL record at line {line_number}") from exc
    if not parsed or not isinstance(parsed[0], dict) or set(parsed[0]) != {"meta"}:
        raise ValueError("first JSONL record must contain only metadata")
    meta = parsed[0]["meta"]
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    rows = []
    seen = set()
    for rec in parsed[1:]:
        if not isinstance(rec, dict) or "failure" in rec or "meta" in rec or "video" not in rec:
            raise ValueError("failure, extra metadata, or malformed body row")
        vid = rec["video"]
        if not isinstance(vid, str) or not vid or vid in seen:
            raise ValueError("invalid or duplicate video row")
        seen.add(vid)
        rows.append(rec)
    return raw, meta, rows


def finite(x, label):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"nonfinite or nonnumeric value: {label}")


def norm_heads(heads):
    try:
        return [tuple(int(v) for v in h) for h in heads]
    except Exception as exc:
        raise ValueError("invalid frozen head list") from exc


def validate_selection(selection_path):
    raw = selection_path.read_bytes()
    obj = json.loads(raw)
    if not isinstance(obj, dict) or list(obj) != [EXPECTED_PAIR]:
        raise ValueError("selection must contain exactly the frozen q2l Action Antonym key")
    top = norm_heads(obj[EXPECTED_PAIR].get("top", []))
    if len(top) != 10 or len(set(top)) != 10:
        raise ValueError("selection top set must contain 10 unique heads")
    if any(not (15 <= layer <= 24 and 0 <= head < 32) for layer, head in top):
        raise ValueError("selection head outside q2l layer range")
    return raw, top


def validate_meta(meta, label, split_sha, selection_top):
    expected = {
        "script": "flow_head_char.py", "mode": "knock", "pair": EXPECTED_PAIR,
        "task": "Action Antonym", "skip_n": 30, "n_per_task": 0,
        "rand_seed": 777, "split_sha256": split_sha, "readout": "fp32_lm_head"
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{label} metadata mismatch: {key}")
    top = norm_heads(meta.get("top", []))
    if top != selection_top:
        raise ValueError(f"{label} frozen top set mismatch")
    lm_sets = meta.get("lm_sets")
    if not isinstance(lm_sets, list) or len(lm_sets) != 10:
        raise ValueError(f"{label} must contain 10 random head sets")
    counts = {}
    for layer, _ in top:
        counts[layer] = counts.get(layer, 0) + 1
    top_set = set(top)
    for group in lm_sets:
        g = norm_heads(group)
        if len(g) != 10 or len(set(g)) != 10 or set(g) & top_set:
            raise ValueError(f"{label} invalid/overlapping random head set")
        if any(not (15 <= layer <= 24 and 0 <= head < 32) for layer, head in g):
            raise ValueError(f"{label} random head outside q2l/layer-head range")
        gc = {}
        for layer, _ in g:
            gc[layer] = gc.get(layer, 0) + 1
        if gc != counts:
            raise ValueError(f"{label} random set is not layer matched")
    if label == "old":
        if meta.get("ks") not in (None, ""):
            raise ValueError("old run must be the original full-condition run")
    else:
        ks = meta.get("ks")
        try:
            parsed = [int(x) for x in ks.split(",")]
        except Exception as exc:
            raise ValueError("new run k list missing/invalid") from exc
        if parsed != list(RESTORE_NEW):
            raise ValueError("new run must contain exactly k=4..10")


def expected_keys_old():
    return {"full", *(f"restore_top{k}" for k in RESTORE_OLD), *RANDOM_KEYS,
            "block_top10", *BLOCK_RANDOM_KEYS}


def validate_rows(rows, label, required_keys):
    for row in rows:
        if set(row) != {"video", "base_margin", "gold_index", "n_options", "d"}:
            raise ValueError(f"{label} body schema mismatch")
        if row["n_options"] != 2 or type(row["gold_index"]) is not int or row["gold_index"] not in (0, 1):
            raise ValueError(f"{label} expected two options and valid gold index")
        finite(row["base_margin"], f"{label}.base_margin")
        d = row["d"]
        if not isinstance(d, dict) or set(d) != required_keys:
            raise ValueError(f"{label} condition key set mismatch")
        for key, value in d.items():
            finite(value, f"{label}.d[{key}]")


def changed(row, key):
    return (row["base_margin"] > 0) != (row["base_margin"] + row["d"][key] > 0)


def prediction(row, margin):
    if margin == 0:
        return None
    return row["gold_index"] if margin > 0 else 1 - row["gold_index"]


def condition_change_counts(rows, key):
    return sum(changed(r, key) for r in rows)


def count_summary(values):
    return {"n_sets": len(values), "mean_changed_videos": sum(values) / len(values),
            "min_changed_videos": min(values), "max_changed_videos": max(values),
            "changed_videos_by_set": values}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", required=True, type=Path)
    ap.add_argument("--new", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--selection", required=True, type=Path)
    ap.add_argument("--summary", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    old_raw, old_meta, old_rows = read_jsonl(args.old)
    new_raw, new_meta, new_rows = read_jsonl(args.new)
    split_raw = args.split.read_bytes()
    split_sha = sha256_bytes(split_raw)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError("split hash differs from frozen split")
    split = json.loads(split_raw)
    candidates = split["tasks"]["Action Antonym"]["dev"][30:]
    if len(candidates) != 156 or len(set(candidates)) != 156:
        raise ValueError("frozen candidate cohort must contain exactly 156 unique videos")
    selection_raw, selected_top = validate_selection(args.selection)

    validate_meta(old_meta, "old", split_sha, selected_top)
    validate_meta(new_meta, "new", split_sha, selected_top)
    if old_meta["lm_sets"] != new_meta["lm_sets"]:
        raise ValueError("old/new layer-matched random sets differ")
    if len(old_rows) != 156 or len(new_rows) != 156:
        raise ValueError("both input cohorts must contain exactly 156 body rows")
    old_ids = [r["video"] for r in old_rows]
    new_ids = [r["video"] for r in new_rows]
    if set(old_ids) != set(candidates) or set(new_ids) != set(candidates):
        raise ValueError("old/new rows do not exactly match frozen dev candidate cohort")
    validate_rows(old_rows, "old", expected_keys_old())
    expected_new = {"full", *(f"restore_top{k}" for k in RESTORE_NEW)}
    validate_rows(new_rows, "new", expected_new)
    old_by = {r["video"]: r for r in old_rows}
    new_by = {r["video"]: r for r in new_rows}
    for vid in old_by:
        if old_by[vid]["gold_index"] != new_by[vid]["gold_index"] or old_by[vid]["n_options"] != new_by[vid]["n_options"]:
            raise ValueError("old/new gold_index or n_options mismatch")
    for field in ("torch", "gpu"):
        if not old_meta.get(field) or old_meta.get(field) != new_meta.get(field):
            raise ValueError(f"old/new runtime metadata mismatch: {field}")

    baseline_ties_old = sum(r["base_margin"] == 0 for r in old_rows)
    baseline_ties_new = sum(r["base_margin"] == 0 for r in new_rows)
    baseline_answer_disagreements = 0
    baseline_answer_ambiguous = 0
    for vid in old_by:
        o, n = old_by[vid], new_by[vid]
        po, pn = prediction(o, o["base_margin"]), prediction(n, n["base_margin"])
        if po is None or pn is None:
            baseline_answer_ambiguous += 1
        elif po != pn:
            baseline_answer_disagreements += 1

    parity = {}
    parity_margin_max = {}
    for key in SHARED_KEYS:
        disagreements = 0
        ambiguous = 0
        change_disagreements = 0
        max_abs_margin_diff = 0.0
        ties_old = ties_new = 0
        for vid in old_by:
            o, n = old_by[vid], new_by[vid]
            om = o["base_margin"] + o["d"][key]
            nm = n["base_margin"] + n["d"][key]
            ties_old += om == 0
            ties_new += nm == 0
            po, pn = prediction(o, om), prediction(n, nm)
            if po is None or pn is None:
                ambiguous += 1
            elif po != pn:
                disagreements += 1
            change_disagreements += changed(o, key) != changed(n, key)
            max_abs_margin_diff = max(max_abs_margin_diff, abs(om - nm))
        parity_margin_max[key] = max_abs_margin_diff
        parity[key] = {
            "answer_disagreements": disagreements,
            "answer_parity_ambiguous_tie_pairs": ambiguous,
            "changed_status_disagreements": change_disagreements
        }

    # The frozen protocol requires exact answer parity for baseline/full/top5/top10.
    if baseline_answer_ambiguous or baseline_answer_disagreements:
        raise ValueError("baseline answer parity failed or is ambiguous because of ties")
    for key in SHARED_KEYS:
        if parity[key]["answer_disagreements"] or parity[key]["answer_parity_ambiguous_tie_pairs"]:
            raise ValueError(f"frozen shared-condition answer parity failed or tied: {key}")
        if parity[key]["changed_status_disagreements"]:
            raise ValueError(f"frozen shared-condition changed-status parity failed: {key}")

    # New rows are authoritative for overlapping sweep keys, matching analyzer semantics.
    changed_counts = {}
    for k in range(0, 11):
        key = "full" if k == 0 else f"restore_top{k}"
        source = new_rows if key in expected_new else old_rows
        changed_counts[str(k)] = {"changed": condition_change_counts(source, key), "n": 156}

    old_random_counts = [condition_change_counts(old_rows, key) for key in RANDOM_KEYS]
    old_block_random_counts = [condition_change_counts(old_rows, key) for key in BLOCK_RANDOM_KEYS]
    old_block_top10 = condition_change_counts(old_rows, "block_top10")

    # Record ties for baseline and each k condition; do not silently interpret a zero margin as a definite answer.
    ties = {
        "baseline_old": baseline_ties_old,
        "baseline_new": baseline_ties_new,
        "post_old": {}, "post_new": {}
    }
    for k in range(0, 11):
        key = "full" if k == 0 else f"restore_top{k}"
        ties["post_old"][str(k)] = sum(r["base_margin"] + r["d"][key] == 0 for r in old_rows) if key in expected_keys_old() else None
        ties["post_new"][str(k)] = sum(r["base_margin"] + r["d"][key] == 0 for r in new_rows) if key in expected_new else None

    summary_bytes = args.summary.read_bytes()
    summary = json.loads(summary_bytes)
    if summary.get("old_sha256") != sha256_bytes(old_raw) or summary.get("new_sha256") != sha256_bytes(new_raw):
        raise ValueError("summary input hashes do not match audited JSONL")
    summary_rows = summary.get("rows")
    if not isinstance(summary_rows, list) or len(summary_rows) != 11:
        raise ValueError("summary must contain k=0..10 rows")
    summary_by_k = {str(r.get("k")): r for r in summary_rows}
    if set(summary_by_k) != {str(k) for k in range(11)}:
        raise ValueError("summary k rows are incomplete or duplicated")
    summary_count_match = True
    for k in range(11):
        sr = summary_by_k[str(k)]
        ours = changed_counts[str(k)]
        if sr.get("n") != 156 or sr.get("changed") != ours["changed"]:
            summary_count_match = False
        rate = ours["changed"] / 156
        if not isinstance(sr.get("rate"), (int, float)) or abs(sr["rate"] - rate) > 1e-12:
            summary_count_match = False
    if not summary_count_match:
        raise ValueError("independent k-counts do not match summary")
    summary_parity = summary.get("parity", {})
    summary_margin_match = True
    for key in SHARED_KEYS:
        if key not in summary_parity:
            raise ValueError("summary parity condition missing")
        expected_flip_disagreement = parity[key]["changed_status_disagreements"]
        if summary_parity[key].get("answer_disagreements") != expected_flip_disagreement:
            raise ValueError("summary parity disagreement count mismatch")
        smd = summary_parity[key].get("max_abs_margin_diff")
        if not isinstance(smd, (int, float)) or not math.isfinite(smd) or abs(smd - parity_margin_max[key]) > 1e-12:
            summary_margin_match = False
    if not summary_margin_match:
        raise ValueError("summary shared-condition margin parity differs")

    result = {
        "audit": {
            "validation": "PASS",
            "old_sha256": sha256_bytes(old_raw),
            "new_sha256": sha256_bytes(new_raw),
            "split_sha256": split_sha,
            "selection_sha256": sha256_bytes(selection_raw),
            "summary_sha256": sha256_bytes(summary_bytes),
            "raw_video_ids_emitted": False,
            "hostnames_emitted": False,
            "absolute_paths_emitted": False
        },
        "design_checks": {
            "task": "Action Antonym", "split": "dev", "path": "q2l",
            "skip_n": 30, "n_candidates": 156,
            "old_rows": len(old_rows), "new_rows": len(new_rows),
            "readout": "fp32_lm_head", "rand_seed": 777,
            "new_k_values": list(RESTORE_NEW),
            "frozen_top_count": len(selected_top),
            "torch_metadata_match": old_meta["torch"] == new_meta["torch"],
            "gpu_metadata_match": old_meta["gpu"] == new_meta["gpu"],
            "frozen_split_and_selection_match": True
        },
        "answer_parity": {
            "baseline_answer_disagreements": baseline_answer_disagreements,
            "baseline_answer_ambiguous_tie_pairs": baseline_answer_ambiguous,
            "baseline_tie_counts": {"old": baseline_ties_old, "new": baseline_ties_new},
            "shared_conditions": parity,
            "summary_changed_status_parity_matches": True,
            "summary_margin_parity_matches": summary_margin_match
        },
        "zero_margin_tie_counts": ties,
        "changed_counts_k_0_to_10": changed_counts,
        "old_random_restore10_changed_count_summary": count_summary(old_random_counts),
        "old_block_top10_changed_count": old_block_top10,
        "old_block_random10_changed_count_summary": count_summary(old_block_random_counts),
        "interpretation": "Post-hoc descriptive dev sweep only; no test split, significance test, or minimum-k claim."
    }
    if args.out.exists():
        raise FileExistsError("output already exists; refusing overwrite")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print("PASS: aggregate audit written; no identifiers or local paths emitted")


if __name__ == "__main__":
    main()
