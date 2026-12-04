"""Resume planning and structural validation for flow_q2l_timing.py.

This module deliberately does not read or summarize effect/timing values. It
validates row shape and finite numeric fields, then returns original cohort
indices still to run. Resumes write to a new shard; they never append/overwrite.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

CONDITIONS = ("standard", "noop_mask", "restore10", "restore5_m1")
EXPECTED_META = {
    "n": 156,
    "reps": 1,
    "skip": 30,
    "conditions": list(CONDITIONS),
    "seed": 0,
    "model": "LLaVA-NeXT-7B-Video-FT",
    "frames": 8,
    "pooling": [8, 12, 12],
    "mode": "eager, use_cache=False, fp32 lm_head",
}


class ResumeValidationError(ValueError):
    pass


def _finite_number(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ResumeValidationError(f"{label} must be a finite number")


def _validate_row(row: Any, expected_video: int) -> None:
    if not isinstance(row, dict):
        raise ResumeValidationError("row must be an object")
    if any(k in row for k in ("error", "failure", "exception")):
        raise ResumeValidationError("failure record is not resumable")
    if row.get("video_number") != expected_video:
        raise ResumeValidationError("row video_number does not match its original cohort index")
    if row.get("gold") not in (0, 1):
        raise ResumeValidationError("gold must be 0 or 1")
    conditions = row.get("conditions")
    if not isinstance(conditions, dict) or set(conditions) != set(CONDITIONS):
        raise ResumeValidationError("condition set mismatch")
    for condition in CONDITIONS:
        reps = conditions[condition]
        if not isinstance(reps, list) or len(reps) != 1:
            raise ResumeValidationError("each condition must contain exactly one completed repetition")
        result = reps[0]
        if not isinstance(result, dict) or any(k in result for k in ("error", "failure", "exception")):
            raise ResumeValidationError("missing result or failed condition")
        for key in ("seconds", "peak_allocated_mib", "peak_reserved_mib", "margin"):
            if key not in result:
                raise ResumeValidationError(f"missing numeric field: {key}")
            _finite_number(result[key], key)
        if result["seconds"] < 0 or result["peak_allocated_mib"] < 0 or result["peak_reserved_mib"] < 0:
            raise ResumeValidationError("time and memory fields cannot be negative")
        if isinstance(result.get("answer"), bool) or result.get("answer") not in (0, 1):
            raise ResumeValidationError("answer must be 0 or 1")


def inspect_source(path: Path, *, split_sha256: str | None = None,
                   selection_sha256: str | None = None,
                   require_prefix: bool = True) -> tuple[dict, list[dict], bool]:
    """Validate a run file; permit only a single malformed final tail line."""
    raw_bytes = path.read_bytes()
    raw_lines = raw_bytes.splitlines()
    if not raw_lines:
        raise ResumeValidationError("source file is empty")
    parsed: list[dict] = []
    truncated_tail = False
    for i, raw in enumerate(raw_lines):
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if i != len(raw_lines) - 1 or truncated_tail or raw_bytes.endswith((b"\n", b"\r")):
                raise ResumeValidationError(f"malformed non-final line {i + 1}") from exc
            truncated_tail = True
            continue
        if not isinstance(obj, dict):
            raise ResumeValidationError(f"line {i + 1} is not an object")
        parsed.append(obj)
    metas = [x["meta"] for x in parsed if set(x) == {"meta"}]
    rows = [x for x in parsed if "video_number" in x]
    if len(parsed) != len(rows) + len(metas):
        raise ResumeValidationError("unrecognized or failure record in source")
    if len(metas) != 1 or parsed[0] != {"meta": metas[0]}:
        raise ResumeValidationError("expected exactly one metadata object on the first valid line")
    meta = metas[0]
    if not isinstance(meta, dict):
        raise ResumeValidationError("metadata must be an object")
    for key, value in EXPECTED_META.items():
        if meta.get(key) != value:
            raise ResumeValidationError(f"metadata mismatch: {key}")
    for key in ("gpu", "torch", "cuda", "split_sha256", "selection_sha256", "timing"):
        if not isinstance(meta.get(key), str) or not meta[key]:
            raise ResumeValidationError(f"missing/invalid metadata: {key}")
    if split_sha256 is not None and meta["split_sha256"] != split_sha256:
        raise ResumeValidationError("split hash mismatch")
    if selection_sha256 is not None and meta["selection_sha256"] != selection_sha256:
        raise ResumeValidationError("selection hash mismatch")
    seen: set[int] = set()
    for row in rows:
        number = row.get("video_number")
        if isinstance(number, bool) or not isinstance(number, int):
            raise ResumeValidationError("video_number must be an integer")
        if number in seen:
            raise ResumeValidationError("duplicate video_number")
        seen.add(number)
        i = number - (meta["skip"] + 1)
        if not 0 <= i < meta["n"]:
            raise ResumeValidationError("video_number outside original cohort")
        _validate_row(row, i + meta["skip"] + 1)
        standard = row["conditions"]["standard"][0]
        noop = row["conditions"]["noop_mask"][0]
        if standard["answer"] != noop["answer"] or abs(standard["margin"] - noop["margin"]) > 0.0001:
            raise ResumeValidationError("no-op parity failure in source")
    ordered = sorted(seen)
    if ordered and ordered != list(range(ordered[0], ordered[0] + len(ordered))):
        raise ResumeValidationError("rows are not a contiguous segment of the original cohort")
    if require_prefix and ordered and ordered[0] != meta["skip"] + 1:
        raise ResumeValidationError("source rows are not a prefix of the original cohort")
    if len(ordered) == meta["n"] and truncated_tail:
        raise ResumeValidationError("complete cohort unexpectedly has a truncated tail")
    return meta, rows, truncated_tail


def merge_segments(source: tuple[dict, list[dict], bool],
                   shard: tuple[dict, list[dict], bool]) -> list[dict]:
    """Return all rows in cohort order after strict metadata/coverage checks."""
    source_meta, source_rows, _ = source
    shard_meta, shard_rows, _ = shard
    marker_keys = {"resume_from_sha256", "resume_from_rows", "resume_start_index"}
    if source_meta != {k: v for k, v in shard_meta.items() if k not in marker_keys}:
        raise ResumeValidationError("source/shard metadata differ")
    rows = source_rows + shard_rows
    numbers = [row["video_number"] for row in rows]
    if len(numbers) != len(set(numbers)):
        raise ResumeValidationError("duplicate video across source and resume shard")
    expected = list(range(source_meta["skip"] + 1, source_meta["skip"] + source_meta["n"] + 1))
    if sorted(numbers) != expected:
        raise ResumeValidationError("merged source and shard do not cover the full cohort")
    return sorted(rows, key=lambda row: row["video_number"])


def remaining_indices(meta: dict, completed_rows: list[dict]) -> list[int]:
    """Indices i in the original videos list; never renumber after resume."""
    done = {row["video_number"] - meta["skip"] - 1 for row in completed_rows}
    if len(done) != len(completed_rows):
        raise ResumeValidationError("duplicate completed cohort index")
    return [i for i in range(meta["n"]) if i not in done]


def condition_order(cohort_i: int) -> tuple[str, ...]:
    """Exactly match the original deterministic rotation for reps=1."""
    offsets = list(range(len(CONDITIONS)))
    random.Random(0).shuffle(offsets)
    offset = offsets[cohort_i % len(CONDITIONS)]
    return CONDITIONS[offset:] + CONDITIONS[:offset]


def warmup_required(cohort_i: int) -> bool:
    """Only original cohort video zero receives the four-condition warmup."""
    return cohort_i == 0


def open_new_shard(path: Path):
    """Exclusive create; an existing shard is an error, never overwritten."""
    return path.open("x", encoding="utf-8")


def same_json_metadata(left: dict, right: dict) -> bool:
    """Compare metadata as serialized JSON (normalizes tuples to arrays)."""
    return left == json.loads(json.dumps(right, allow_nan=False))

