import importlib.util
import pathlib
import tempfile
import unittest
import sys
import types
import json

# These tests exercise stdlib validation/writing paths; numerical analysis is deliberately not run.
numpy_stub = types.ModuleType("numpy")
scipy_stub = types.ModuleType("scipy")
scipy_stats_stub = types.ModuleType("scipy.stats")
scipy_stub.stats = scipy_stats_stub
sys.modules.setdefault("numpy", numpy_stub)
sys.modules.setdefault("scipy", scipy_stub)
sys.modules.setdefault("scipy.stats", scipy_stats_stub)

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("attention_analyzer", HERE / "analyze_attention_control.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
io_spec = importlib.util.spec_from_file_location("attention_control_io", HERE / "attention_control_io.py")
io_mod = importlib.util.module_from_spec(io_spec)
io_spec.loader.exec_module(io_mod)

def valid_meta(path="q2l"):
    meta = {key: "same" for key in mod.CROSS_CELL_KEYS}
    meta.update(split_sha256=mod.PINNED_SPLIT_SHA256,
                control_sha256=mod.PINNED_CONTROL_SHA256,
                selection_sha256=mod.PINNED_SELECTION_SHA256[path],
                readout="fp32_lm_head", fp32_readout=True, seed=0,
                rand_seed=777, n_random=10, num_frames=8,
                pooling_shape=[8, 12, 12], force_eager=True)
    return meta

class ValidationTests(unittest.TestCase):
    def test_cross_cell_metadata_accepts_same_config_and_seed(self):
        meta = valid_meta("q2l")
        q2l_meta = mod.validate_cross_cell_meta(meta, path="q2l")
        wrong_control_hash = dict(meta, control_sha256="wrong")
        with self.assertRaisesRegex(ValueError, "frozen control"):
            mod.validate_cross_cell_meta(wrong_control_hash, path="q2l")
        wrong_readout = dict(meta, readout="bf16")
        with self.assertRaisesRegex(ValueError, "frozen measurement"):
            mod.validate_cross_cell_meta(wrong_readout, path="q2l")
        v2q = dict(meta, selection_sha256=mod.PINNED_SELECTION_SHA256["v2q"])
        self.assertEqual(mod.validate_cross_cell_meta(v2q, q2l_meta, path="v2q"), q2l_meta)

    def test_cross_cell_runtime_config_or_seed_mismatch_fails(self):
        base = valid_meta("q2l")
        for key in ("model_config_sha256", "torch", "gpu", "seed", "rand_seed", "control_sha256"):
            changed = dict(base, **{key: "different"})
            expected = "frozen control" if key == "control_sha256" else "frozen measurement" if key in ("seed", "rand_seed") else "cross-cell"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, expected):
                mod.validate_cross_cell_meta(changed, base, path="q2l")

    def test_run_metadata_split_hash_is_pinned(self):
        meta = valid_meta("q2l")
        meta["split_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "split SHA-256"):
            mod.validate_cross_cell_meta(meta, path="q2l")

    def test_missing_cross_cell_metadata_fails_closed(self):
        incomplete = valid_meta("q2l")
        del incomplete["gpu"]
        with self.assertRaisesRegex(ValueError, "missing required"):
            mod.validate_cross_cell_meta(incomplete, path="q2l")
        incomplete["gpu"] = None
        with self.assertRaisesRegex(ValueError, "missing required"):
            mod.validate_cross_cell_meta(incomplete, path="q2l")

    def test_per_video_gold_and_option_count_mismatch_fails(self):
        new = {"opaque-id": {"gold_index": 0, "n_options": 2}}
        mod.validate_reference_labels(new, {"opaque-id": {"gold_index": 0, "n_options": 2}})
        for field, value in (("gold_index", 1), ("n_options", 3)):
            bad = {"opaque-id": {"gold_index": 0, "n_options": 2}}
            bad["opaque-id"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                mod.validate_reference_labels(new, bad)

    def test_binary_label_domain_enforced_for_both_sources(self):
        valid = {"v": {"gold_index": 0, "n_options": 2}}
        for source in ("new", "old"):
            for field, value in (("n_options", 3), ("n_options", 1), ("gold_index", -1), ("gold_index", 2)):
                changed_row = dict(valid["v"])
                changed_row[field] = value
                changed = {"v": changed_row}
                pair = (changed, valid) if source == "new" else (valid, changed)
                with self.subTest(source=source, field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    mod.validate_reference_labels(*pair)

    def test_missing_reference_fails(self):
        with self.assertRaisesRegex(ValueError, "cohort"):
            mod.validate_reference_labels({"a": {}}, {})

    def test_analyzer_rejects_wrong_split_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = pathlib.Path(tmp) / "wrong-split.json"
            split.write_text("{}")
            with self.assertRaisesRegex(ValueError, "split SHA-256"):
                mod.validate_split_hash(split)

    def test_runner_pins_artifacts_before_model_load(self):
        source = (HERE / "flow_attention_control.py").read_text()
        self.assertLess(source.index("if split_sha256 != PINNED_SPLIT_SHA256"), source.index("model, processor, dataset = load_model_and_dataset("))
        self.assertLess(source.index("if control_sha256 != PINNED_CONTROL_SHA256"), source.index("model, processor, dataset = load_model_and_dataset("))
        self.assertLess(source.index("frozen selection SHA-256 mismatch; refusing model load"), source.index("model, processor, dataset = load_model_and_dataset("))
        self.assertLess(source.index("model_config_sha256 = sha256_file(model_config_path)"), source.index("model, processor, dataset = load_model_and_dataset("))
        analyzer = (HERE / "analyze_attention_control.py").read_text()
        main_start = analyzer.index("def main():")
        self.assertLess(analyzer.index("validate_split_hash(a.split)", main_start), analyzer.index("preflight_all_cells(a.new_dir", main_start))
        runner = source
        self.assertIn('task not in ("Action Antonym", "Scene Transition")', runner)


    def test_resume_source_metadata_and_rows_fail_closed(self):
        meta = {key: "same" for key in io_mod.RESUME_META_KEYS}
        meta.update(part="test", mode="knock", pair="q2l:Action Antonym", task="Action Antonym",
                    top=[[1, 2]], control=[[1, 3]], control_sha256="control", selection_sha256="selection",
                    model_config_sha256="config", model_id="model", seed=0, rand_seed=777, n_random=10,
                    num_frames=8, pooling_shape=[8, 12, 12], force_eager=True, fp32_readout=True,
                    split_sha256="split", torch="torch", gpu="gpu", readout="fp32_lm_head")
        row = {"video": "opaque-v", "base_margin": 0.2, "gold_index": 1, "n_options": 2,
               "d": {key: 0.1 for key in io_mod.REQUIRED_D_KEYS}}
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "resume.jsonl"
            source.write_text(json.dumps({"meta": meta}) + "\n" + json.dumps(row) + "\n")
            self.assertEqual(io_mod.load_done_from([source], meta, ["opaque-v"]), {"opaque-v"})
            corrupt_meta = dict(meta, seed=99)
            source.write_text(json.dumps({"meta": corrupt_meta}) + "\n" + json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                io_mod.load_done_from([source], meta, ["opaque-v"])
            corrupt_row = dict(row, d={"full": 0.1})
            source.write_text(json.dumps({"meta": meta}) + "\n" + json.dumps(corrupt_row) + "\n")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                io_mod.load_done_from([source], meta, ["opaque-v"])
            with self.assertRaisesRegex(ValueError, "outside current cohort"):
                io_mod.load_done_from([source], meta, ["other"])

    def test_runner_output_create_is_exclusive_and_missing_video_is_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run.jsonl"
            io_mod.write_run_header(output, {"mode": "knock"})
            self.assertTrue(output.read_text().endswith("\n"))
            with self.assertRaises(FileExistsError):
                io_mod.write_run_header(output, {"mode": "knock"})
        with self.assertRaisesRegex(SystemExit, "MISSING required video"):
            io_mod.abort_missing_video("opaque-v")

    def test_all_four_cells_preflight_before_endpoint_phase(self):
        calls = []
        original = mod.preflight_cell
        def stub(new_dir, old_dir, split, label, path, short, task, shared, old_hashes, frozen_control):
            calls.append(label)
            if label == mod.CELLS[-1][0]:
                raise ValueError("synthetic final-cell parity failure")
            return ({"new": {}, "old": {}, "files": [], "parity": 0.0}, shared)
        mod.preflight_cell = stub
        try:
            with self.assertRaisesRegex(ValueError, "final-cell"):
                mod.preflight_all_cells("unused", "unused", {}, {}, {})
        finally:
            mod.preflight_cell = original
        self.assertEqual(calls, [cell[0] for cell in mod.CELLS])
        source = (HERE / "analyze_attention_control.py").read_text()
        main_start = source.index("def main():")
        self.assertLess(source.index("preflight_all_cells(a.new_dir", main_start), source.index("dev_of = lambda", main_start))


    def test_old_parity_compares_baseline_plus_treatment_margin(self):
        old = {"v": {"base_margin": 1.0, "d": {"full": -0.5, "restore_top10": -0.2}}}
        new = {"v": {"base_margin": 1.009, "d": {"full": -0.491, "restore_top10": -0.191}}}
        with self.assertRaisesRegex(ValueError, "parity failure"):
            mod.validate_old_parity(new, old, ["v"])

    def test_preflight_cell_validates_cohort_and_old_parity_before_return(self):
        original_names = mod.TEST_NAMES
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp); newdir = root / "new"; olddir = root / "old"
                newdir.mkdir(); olddir.mkdir()
                oldname = "old-q2l-aa.jsonl"
                mod.TEST_NAMES = {"q2l-AA": [oldname]}
                split = {"Action Antonym": {"test": ["vid"]}}
                meta = valid_meta("q2l")
                meta.update(part="test", task="Action Antonym", pair="q2l:Action Antonym", mode="knock", top=[[1, 2]], control=[[1, 3]])
                frozen_control = {"q2l": {"top": [[1, 2]], "control": [[1, 3]]}}
                old_d = {"full": -1.0, "restore_top10": 0.2, **{f"restore_lm{i}": 0.3 for i in range(10)}}
                new_d = {"full": -1.0, "restore_top10": 0.2, "restore_attn": 0.4, "block_attn": -0.3}
                old = {"video": "vid", "base_margin": 1.0, "gold_index": 0, "n_options": 2, "d": old_d}
                new = {"video": "vid", "base_margin": 1.0, "gold_index": 0, "n_options": 2, "d": new_d}
                (newdir / "q2l_AA_attn_part.jsonl").write_text(json.dumps({"meta": meta})+"\n"+json.dumps(new)+"\n")
                (olddir / oldname).write_text(json.dumps({"meta": {}})+"\n"+json.dumps(old)+"\n")
                old_path = olddir / oldname
                old_hashes = {"q2l-AA": {oldname: __import__("hashlib").sha256(old_path.read_bytes()).hexdigest()}}
                ready, shared = mod.preflight_cell(newdir, olddir, split, "q2l-AA", "q2l", "AA", "Action Antonym", None, old_hashes, frozen_control)
                self.assertEqual(ready["parity"], 0.0)
                mismatched_control = {"q2l": {"top": [[1, 2]], "control": [[1, 4]]}}
                with self.assertRaisesRegex(ValueError, "membership mismatch"):
                    mod.preflight_cell(newdir, olddir, split, "q2l-AA", "q2l", "AA", "Action Antonym", None, old_hashes, mismatched_control)
                corrupt = dict(old, base_margin=1.2)
                old_path.write_text(json.dumps({"meta": {}})+"\n"+json.dumps(corrupt)+"\n")
                old_hashes["q2l-AA"][oldname] = __import__("hashlib").sha256(old_path.read_bytes()).hexdigest()
                with self.assertRaisesRegex(ValueError, "parity failure"):
                    mod.preflight_cell(newdir, olddir, split, "q2l-AA", "q2l", "AA", "Action Antonym", None, old_hashes, frozen_control)
        finally:
            mod.TEST_NAMES = original_names


    def test_selection_sha_is_pinned_per_path_not_equal_cross_cell(self):
        q = valid_meta("q2l")
        shared = mod.validate_cross_cell_meta(q, path="q2l")
        v = dict(q, selection_sha256=mod.PINNED_SELECTION_SHA256["v2q"])
        self.assertEqual(mod.validate_cross_cell_meta(v, shared, path="v2q"), shared)
        with self.assertRaisesRegex(ValueError, "path-specific"):
            mod.validate_cross_cell_meta(q, shared, path="v2q")

    def test_frozen_old_manifest_and_hashes(self):
        manifest = HERE.parents[1] / "results/mtf_heldout_primary_20261204.json"
        expected = mod.validate_old_manifest(manifest)
        self.assertEqual(set(expected), {c[0] for c in mod.CELLS})
        with tempfile.TemporaryDirectory() as tmp:
            file = pathlib.Path(tmp) / "old.jsonl"
            file.write_text("{}\n")
            digest = __import__("hashlib").sha256(file.read_bytes()).hexdigest()
            mod.validate_old_file_hash(file, digest)
            file.write_text("{ }\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                mod.validate_old_file_hash(file, digest)
            altered_manifest = pathlib.Path(tmp) / "manifest.json"
            altered_manifest.write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                mod.validate_old_manifest(altered_manifest)

    def test_resume_requires_first_metadata_and_terminal_newline(self):
        meta = {key: "same" for key in io_mod.RESUME_META_KEYS}
        row = {"video": "opaque-v", "base_margin": 0.2, "gold_index": 1, "n_options": 2,
               "d": {key: 0.1 for key in io_mod.REQUIRED_D_KEYS}}
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "resume.jsonl"
            source.write_text(json.dumps(row)+"\n"+json.dumps({"meta": meta})+"\n")
            with self.assertRaisesRegex(ValueError, "first record"):
                io_mod.load_done_from([source], meta, ["opaque-v"])
            source.write_text(json.dumps({"meta": meta})+"\n"+json.dumps(row))
            with self.assertRaisesRegex(ValueError, "end with newline"):
                io_mod.load_done_from([source], meta, ["opaque-v"])

    def test_report_has_real_trailing_newline_and_exclusive_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp) / "summary.json"
            mod.write_report({"ok": True}, target)
            raw = target.read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            self.assertTrue(raw.endswith(b"\n"))
            self.assertEqual(__import__("json").loads(raw), {"ok": True})
            with self.assertRaises(FileExistsError):
                mod.write_report({"ok": False}, target)

if __name__ == "__main__":
    unittest.main(verbosity=2)
