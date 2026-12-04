"""Validate, merge and attest the interrupted q2l timing run locally.

This emits no timing/effect summary. The merged JSONL is compatible with the
existing local diagnostics reader; provenance is placed in a sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from q2l_timing_resume import inspect_source, merge_segments, ResumeValidationError

FROZEN_SPLIT_SHA256 = "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
FROZEN_SELECTION_SHA256 = "807be063b8fe26f387079d8e8e5b10cbe9609debf14d0383459673484b00f2c3"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def current_script_hash(repo: Path, commit: str, relative_path: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "show", f"{commit}:{relative_path}"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return sha256_bytes(proc.stdout)


def validate_merge(source_path: Path, shard_path: Path, out_path: Path, *,
                   split_path: Path, selection_path: Path,
                   source_script_sha256: str, source_commit: str,
                   resume_script_sha256: str,
                   resume_script_commit: str = "unrecorded") -> tuple[Path, Path]:
    split_sha = sha256_bytes(split_path.read_bytes())
    selection_sha = sha256_bytes(selection_path.read_bytes())
    resume_script_sha = resume_script_sha256
    if split_sha != FROZEN_SPLIT_SHA256 or selection_sha != FROZEN_SELECTION_SHA256:
        raise ResumeValidationError("split/selection differ from frozen timing design")
    source_bytes = source_path.read_bytes()
    shard_bytes = shard_path.read_bytes()
    source_sha = sha256_bytes(source_bytes)
    shard_sha = sha256_bytes(shard_bytes)

    source = inspect_source(source_path, split_sha256=split_sha,
                            selection_sha256=selection_sha)
    shard = inspect_source(shard_path, split_sha256=split_sha,
                           selection_sha256=selection_sha, require_prefix=False)
    meta, source_rows, source_tail = source
    shard_meta, shard_rows, shard_tail = shard
    if source_tail:
        # The only tolerated source damage is the observed un-terminated EOF tail.
        if source_bytes.endswith((b"\n", b"\r")):
            raise ResumeValidationError("source tail is newline-terminated, not a crash-truncated record")
    if shard_tail:
        raise ResumeValidationError("resume shard has a truncated record")
    marker = {k: shard_meta.get(k) for k in (
        "resume_from_sha256", "resume_from_rows", "resume_start_index", "resume_script_sha256")}
    if marker["resume_from_sha256"] != source_sha:
        raise ResumeValidationError("shard does not bind to the exact interrupted source bytes")
    if marker["resume_from_rows"] != len(source_rows) or marker["resume_start_index"] != len(source_rows):
        raise ResumeValidationError("resume marker does not continue after the source prefix")
    if marker["resume_script_sha256"] is not None and marker["resume_script_sha256"] != resume_script_sha:
        raise ResumeValidationError("resume script hash does not match shard metadata")
    if len(source_rows) != 95 or len(shard_rows) != 61:
        raise ResumeValidationError("expected source/shard row counts 95 and 61")
    merged_rows = merge_segments(source, shard)
    expected_numbers = list(range(31, 187))
    if [r["video_number"] for r in merged_rows] != expected_numbers:
        raise ResumeValidationError("merged cohort is not exactly original video numbers 31–186")
    for row in merged_rows:
        for condition in row["conditions"].values():
            result = condition[0]
            seconds = result["seconds"]
            if not math.isfinite(seconds) or seconds <= 0:
                raise ResumeValidationError("all timing values must be finite and positive")
    # inspect_source checks no-op answer/margin parity for every source and shard row.

    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite merged output: {out_path}")
    sidecar_path = out_path.with_suffix(out_path.suffix + ".provenance.json")
    if sidecar_path.exists():
        raise FileExistsError(f"refusing to overwrite provenance sidecar: {sidecar_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged_bytes = (json.dumps({"meta": meta}, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    for row in merged_rows:
        merged_bytes += (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
    provenance = {
        "artifact": "merged q2l timing JSONL",
        "source_file": source_path.name,
        "source_sha256": source_sha,
        "source_complete_rows": len(source_rows),
        "source_truncated_final_record_discarded": bool(source_tail),
        "resume_shard_file": shard_path.name,
        "resume_shard_sha256": shard_sha,
        "resume_shard_complete_rows": len(shard_rows),
        "merged_rows": len(merged_rows),
        "video_numbers": [31, 186],
        "split_sha256": split_sha,
        "selection_sha256": selection_sha,
        "source_script_commit": source_commit,
        "source_script_sha256_reconstructed_from_commit": source_script_sha256,
        "resume_script_commit": resume_script_commit,
        "resume_script_sha256": resume_script_sha,
        "runtime_identity": {k: meta.get(k) for k in
                              ("gpu", "torch", "cuda", "model", "frames", "pooling", "mode")},
        "checks": {
            "metadata_and_runtime_match": True,
            "source_and_shard_hash_binding": True,
            "full_original_cohort_and_unique_rows": True,
            "all_values_finite": True,
            "all_timing_values_positive": True,
            "no_op_answer_and_margin_parity": True,
        },
        "limitation": "The interrupted run metadata has no source script hash; that hash is reconstructed from the supplied tracked commit and cannot prove the exact in-memory bytes used for the first 95 rows. The resume shard predates a resume-script hash marker, so its script identity is reconstructed from the supplied tracked commit and is not proven by the shard itself.",
        "merged_sha256": sha256_bytes(merged_bytes),
    }
    sidecar_bytes = (json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with out_path.open("xb") as f:
        f.write(merged_bytes)
        f.flush()
    with sidecar_path.open("xb") as f:
        f.write(sidecar_bytes)
        f.flush()
    return out_path, sidecar_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--source-commit", default="17260f8")
    parser.add_argument("--resume-commit", default="49ac80d")
    parser.add_argument("--source-script-path", default="scripts/mtf_v2/flow_q2l_timing.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source_script_sha = current_script_hash(args.repo, args.source_commit, args.source_script_path)
    resume_script_sha = current_script_hash(args.repo, args.resume_commit, args.source_script_path)
    out, sidecar = validate_merge(
        args.source, args.shard, args.out, split_path=args.split,
        selection_path=args.selection, source_script_sha256=source_script_sha,
        source_commit=args.source_commit, resume_script_sha256=resume_script_sha,
        resume_script_commit=args.resume_commit,
    )
    print(json.dumps({"merged": str(out), "provenance": str(sidecar), "rows": 156}))


if __name__ == "__main__":
    main()
