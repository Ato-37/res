import json
import math
import random
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import q2l_timing_resume as r
import q2l_timing_merge_audit as merge_audit


def metadata():
    m = dict(r.EXPECTED_META)
    m.update(gpu="synthetic", torch="synthetic", cuda="synthetic",
             split_sha256="s" * 64, selection_sha256="t" * 64,
             timing="synthetic")
    return m


def row(video):
    return {
        "video_number": video,
        "gold": 0,
        "conditions": {
            c: [{"seconds": 1.0, "peak_allocated_mib": 2.0,
                 "peak_reserved_mib": 3.0, "answer": 0, "margin": 0.25}]
            for c in r.CONDITIONS
        },
    }


def write_source(path, rows, tail=None, meta=None):
    with path.open("wb") as f:
        f.write((json.dumps({"meta": meta or metadata()}) + "\n").encode())
        for obj in rows:
            f.write((json.dumps(obj, allow_nan=True) + "\n").encode())
        if tail is not None:
            f.write(tail)


class ResumeTests(unittest.TestCase):
    def test_95_rows_resume_at_original_index_and_preserve_rotation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "source.jsonl"
            write_source(p, [row(v) for v in range(31, 126)], b'{"video_number":')
            meta, rows, truncated = r.inspect_source(p)
            remaining = r.remaining_indices(meta, rows)
            self.assertTrue(truncated)
            self.assertEqual(len(rows), 95)
            self.assertEqual(remaining[0], 95)
            self.assertEqual(31 + remaining[0], 126)
            offsets = list(range(4)); random.Random(0).shuffle(offsets)
            expected = r.CONDITIONS[offsets[95 % 4]:] + r.CONDITIONS[:offsets[95 % 4]]
            self.assertEqual(r.condition_order(95), expected)
            self.assertFalse(r.warmup_required(95))
            self.assertTrue(r.warmup_required(0))

    def test_merge_complete_source_and_resume_segments(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            source_path, shard_path = d / "source.jsonl", d / "shard.jsonl"
            write_source(source_path, [row(v) for v in range(31, 126)], b'{"truncated":')
            shard_meta = metadata()
            shard_meta.update(resume_from_sha256="x" * 64, resume_from_rows=95,
                              resume_start_index=95)
            write_source(shard_path, [row(v) for v in range(126, 187)])
            # Add resume provenance to the shard metadata without touching its rows.
            lines = shard_path.read_text().splitlines()
            shard_path.write_text(json.dumps({"meta": shard_meta}) + "\n" + "\n".join(lines[1:]) + "\n")
            src = r.inspect_source(source_path)
            shd = r.inspect_source(shard_path, require_prefix=False)
            self.assertEqual(len(r.merge_segments(src, shd)), 156)

    def test_bad_metadata_duplicate_failure_and_nonfinite_rejected(self):
        cases = []
        bad_meta = metadata(); bad_meta["skip"] = 29
        cases.append(({"meta": bad_meta}, [row(31)]))
        cases.append(({"meta": metadata()}, [row(31), row(31)]))
        failed = row(31); failed["failure"] = "synthetic"
        cases.append(({"meta": metadata()}, [failed]))
        nonfinite = row(31); nonfinite["conditions"]["standard"][0]["margin"] = math.nan
        cases.append(({"meta": metadata()}, [nonfinite]))
        for meta_obj, rows in cases:
            with self.subTest(rows=rows):
                with tempfile.TemporaryDirectory() as d:
                    p = Path(d) / "source.jsonl"
                    with p.open("w") as f:
                        f.write(json.dumps(meta_obj) + "\n")
                        for obj in rows: f.write(json.dumps(obj, allow_nan=True) + "\n")
                    with self.assertRaises(r.ResumeValidationError):
                        r.inspect_source(p)

    def test_nonfinal_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "source.jsonl"
            p.write_text(json.dumps({"meta": metadata()}) + "\n{bad\n" + json.dumps(row(31)) + "\n")
            with self.assertRaises(r.ResumeValidationError):
                r.inspect_source(p)

    def test_malformed_line_with_newline_is_not_a_truncated_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "source.jsonl"
            p.write_text(json.dumps({"meta": metadata()}) + "\n" + json.dumps(row(31)) + "\n{bad\n")
            with self.assertRaises(r.ResumeValidationError):
                r.inspect_source(p)

    def test_new_shard_is_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "shard.jsonl"
            p.write_text("preserve")
            with self.assertRaises(FileExistsError):
                r.open_new_shard(p)
            self.assertEqual(p.read_text(), "preserve")

    def test_json_metadata_equality_normalizes_tuple_fields(self):
        decoded = metadata()
        runtime = dict(decoded, pooling=(8, 12, 12), conditions=tuple(r.CONDITIONS))
        self.assertTrue(r.same_json_metadata(decoded, runtime))
        runtime["skip"] = 31
        self.assertFalse(r.same_json_metadata(decoded, runtime))

    def test_merge_audit_emits_exclusive_merged_jsonl_and_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            source, shard = d / "source.jsonl", d / "shard.jsonl"
            split, selection = d / "split.json", d / "selection.json"
            resume_script, out = d / "resume.py", d / "merged.jsonl"
            split.write_text('{"split":"synthetic"}')
            selection.write_text('{"selection":"synthetic"}')
            resume_script.write_text("synthetic runner\n")
            marker_meta = metadata()
            marker_meta["split_sha256"] = merge_audit.sha256_bytes(split.read_bytes())
            marker_meta["selection_sha256"] = merge_audit.sha256_bytes(selection.read_bytes())
            write_source(source, [row(v) for v in range(31, 126)], b'{"truncated":', marker_meta)
            marker_meta = metadata()
            marker_meta["split_sha256"] = merge_audit.sha256_bytes(split.read_bytes())
            marker_meta["selection_sha256"] = merge_audit.sha256_bytes(selection.read_bytes())
            marker_meta.update(resume_from_sha256=merge_audit.sha256_bytes(source.read_bytes()),
                               resume_from_rows=95, resume_start_index=95)
            with shard.open("w") as f:
                f.write(json.dumps({"meta": marker_meta}) + "\n")
                for v in range(126, 187): f.write(json.dumps(row(v)) + "\n")
            # Synthetic fixtures use synthetic digests; the production CLI keeps frozen pins.
            with self.assertRaises(r.ResumeValidationError):
                merge_audit.validate_merge(
                    source, shard, out, split_path=split, selection_path=selection,
                    source_script_sha256="a" * 64, source_commit="synthetic-commit",
                    resume_script_sha256=merge_audit.sha256_bytes(resume_script.read_bytes()),
                    resume_script_commit="synthetic-resume-commit")
            pin_split = mock.patch.object(merge_audit, "FROZEN_SPLIT_SHA256", marker_meta["split_sha256"])
            pin_selection = mock.patch.object(merge_audit, "FROZEN_SELECTION_SHA256", marker_meta["selection_sha256"])
            pin_split.start(); pin_selection.start()
            self.addCleanup(pin_split.stop); self.addCleanup(pin_selection.stop)
            merged, sidecar = merge_audit.validate_merge(
                source, shard, out, split_path=split, selection_path=selection,
                source_script_sha256="a" * 64, source_commit="synthetic-commit",
                resume_script_sha256=merge_audit.sha256_bytes(resume_script.read_bytes()),
                resume_script_commit="synthetic-resume-commit")
            self.assertTrue(merged.exists()); self.assertTrue(sidecar.exists())
            out_lines = merged.read_text().splitlines()
            self.assertEqual(len(out_lines), 157)
            original_meta = metadata()
            original_meta["split_sha256"] = merge_audit.sha256_bytes(split.read_bytes())
            original_meta["selection_sha256"] = merge_audit.sha256_bytes(selection.read_bytes())
            self.assertEqual(json.loads(out_lines[0]), {"meta": original_meta})
            self.assertEqual(json.loads(sidecar.read_text())["merged_rows"], 156)
            with self.assertRaises(FileExistsError):
                merge_audit.validate_merge(
                    source, shard, out, split_path=split, selection_path=selection,
                    source_script_sha256="a" * 64, source_commit="synthetic-commit",
                    resume_script_sha256=merge_audit.sha256_bytes(resume_script.read_bytes()),
                    resume_script_commit="synthetic-resume-commit")


if __name__ == "__main__":
    unittest.main()
