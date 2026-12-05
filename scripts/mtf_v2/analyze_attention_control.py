#!/usr/bin/env python3
"""Analysis fixed before running: experiments/2026-12-05_attention_control_plan.md.

Per video: contrast = |d restore_attn| - |d restore_top10| (positive: the frozen top 10 stays closer to the normal margin).
Mean, video bootstrap 95% (20000, seed 0), paired t, Holm over the four cells. Parity against the stored held-out runs.
Usage: analyze_attention_control.py --new_dir DIR --old_dir DIR --out FILE.json
"""
import argparse, glob, hashlib, json, math, pathlib, re
import numpy as np
from scipy import stats
from analyze_frozen_heldout import TEST_NAMES, holm, read_jsonl, video_boot_ci

CELLS = (("q2l-AA", "q2l", "AA", "Action Antonym"), ("q2l-ST", "q2l", "ST", "Scene Transition"),
         ("v2q-AA", "v2q", "AA", "Action Antonym"), ("v2q-ST", "v2q", "ST", "Scene Transition"))
PARITY_ATOL = 0.01
PINNED_SPLIT_SHA256 = "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
PINNED_CONTROL_SHA256 = "426f1ad1b3958b3def9691481e10a6af7cd3c619204330ea2e89eb9dc7cedb71"
PINNED_OLD_MANIFEST_SHA256 = "58ef0d4166fa2e95aa1847a5da753f7f87bf6316087066b32f8ddeeb63395309"
PINNED_SELECTION_SHA256 = {"q2l": "807be063b8fe26f387079d8e8e5b10cbe9609debf14d0383459673484b00f2c3", "v2q": "189dfaab59931e53a5341a149cb5a776e55c74f74ba669c4ffc8bd30022ec722"}
CROSS_CELL_KEYS = ("model_id", "model_config_sha256", "torch", "gpu", "readout", "fp32_readout", "seed", "rand_seed", "n_random", "num_frames", "pooling_shape", "force_eager", "split_sha256", "control_sha256")
NEW_D_KEYS = ("full", "restore_top10", "restore_attn", "block_attn")
OLD_D_KEYS = ("full", "restore_top10", *(f"restore_lm{i}" for i in range(10)))


def validate_split_hash(path):
    actual = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    if actual != PINNED_SPLIT_SHA256:
        raise ValueError("frozen split SHA-256 mismatch")
    return actual


def validate_cross_cell_meta(meta, shared=None, path=None):
    missing = [k for k in CROSS_CELL_KEYS if meta.get(k) is None or meta.get(k) == ""]
    if missing:
        raise ValueError("missing required cross-cell metadata: " + ",".join(missing))
    if meta["split_sha256"] != PINNED_SPLIT_SHA256:
        raise ValueError("run metadata frozen split SHA-256 mismatch")
    if meta["control_sha256"] != PINNED_CONTROL_SHA256:
        raise ValueError("run metadata frozen control SHA-256 mismatch")
    if meta["readout"] != "fp32_lm_head" or meta["fp32_readout"] is not True or meta["seed"] != 0 or meta["rand_seed"] != 777 or meta["n_random"] != 10 or meta["num_frames"] != 8 or meta["pooling_shape"] != [8, 12, 12] or meta["force_eager"] is not True:
        raise ValueError("run metadata differs from frozen measurement conditions")
    if path not in PINNED_SELECTION_SHA256 or meta.get("selection_sha256") != PINNED_SELECTION_SHA256[path]:
        raise ValueError("path-specific frozen selection SHA-256 mismatch")
    current = {k: meta[k] for k in CROSS_CELL_KEYS}
    if shared is not None and current != shared:
        raise ValueError("cross-cell model/runtime/config/seed metadata mismatch")
    return current


def validate_reference_labels(new, old):
    if set(new) != set(old):
        raise ValueError("old-reference cohort mismatch")
    for video in new:
        for field in ("gold_index", "n_options"):
            if field not in new[video] or field not in old[video] or new[video][field] != old[video][field]:
                raise ValueError(f"per-ID {field} mismatch")
        for source, row in (("new", new[video]), ("old", old[video])):
            n_options, gold_index = row["n_options"], row["gold_index"]
            if type(n_options) is not int or n_options != 2:
                raise ValueError(f"{source} per-ID n_options must equal 2")
            if type(gold_index) is not int or not 0 <= gold_index < 2:
                raise ValueError(f"{source} per-ID gold_index must be 0 or 1")


def validate_record_values(rows, source):
    required = NEW_D_KEYS if source == "new" else OLD_D_KEYS
    for row in rows:
        if not math.isfinite(float(row.get("base_margin", float("nan")))):
            raise ValueError(f"{source} nonfinite/missing base_margin")
        d = row.get("d")
        if not isinstance(d, dict) or not set(required).issubset(d):
            raise ValueError(f"{source} missing required d keys")
        for key in required:
            if not math.isfinite(float(d[key])):
                raise ValueError(f"{source} nonfinite d[{key}]")


def validate_old_manifest(path):
    raw = pathlib.Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINNED_OLD_MANIFEST_SHA256:
        raise ValueError("frozen old-result manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    expected = {}
    for label, *_ in CELLS:
        expected[label] = {item["name"]: item["sha256"] for item in manifest["provenance"][label]["files"]}
    return expected


def validate_old_file_hash(path, expected_sha256):
    actual = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"old-reference SHA-256 mismatch: {pathlib.Path(path).name}")
    return actual


def validate_old_parity(new, old, videos, atol=PARITY_ATOL):
    parity = max(max(abs(new[v]["base_margin"] - old[v]["base_margin"]),
                     abs((new[v]["base_margin"] + new[v]["d"]["full"]) - (old[v]["base_margin"] + old[v]["d"]["full"])),
                     abs((new[v]["base_margin"] + new[v]["d"]["restore_top10"]) - (old[v]["base_margin"] + old[v]["d"]["restore_top10"]))) for v in videos)
    if parity > atol:
        raise ValueError(f"old parity failure {parity}")
    return parity


def preflight_cell(new_dir, old_dir, split_tasks, label, path, short, task, shared_meta, old_hashes, frozen_control):
    new, files = {}, []
    for f in sorted(glob.glob(str(pathlib.Path(new_dir) / f"{path}_{short}_attn*.jsonl"))):
        meta, rows = read_jsonl(pathlib.Path(f))
        if meta.get("part") != "test" or meta.get("task") != task or meta.get("pair") != f"{path}:Action Antonym" or meta.get("mode") != "knock":
            raise ValueError(f"{label}: metadata mismatch")
        shared_meta = validate_cross_cell_meta(meta, shared_meta, path)
        if meta.get("control") != frozen_control[path]["control"] or meta.get("top") != frozen_control[path]["top"]:
            raise ValueError(f"{label}: frozen control/top membership mismatch")
        files.append({"name": pathlib.Path(f).name, "sha256": hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()})
        for row in rows:
            if row["video"] in new:
                raise ValueError(f"{label}: duplicate video")
            new[row["video"]] = row
    expected = set(split_tasks[task]["test"])
    if set(new) != expected:
        raise ValueError(f"{label}: incomplete cohort {len(new)}/{len(expected)}")
    old_paths = [pathlib.Path(old_dir) / name for name in TEST_NAMES[label]]
    for old_path in old_paths:
        if old_path.name not in old_hashes[label]:
            raise ValueError(f"{label}: old reference absent from pinned manifest")
        validate_old_file_hash(old_path, old_hashes[label][old_path.name])
    old_rows = [row for old_path in old_paths for row in read_jsonl(old_path)[1]]
    old = {row["video"]: row for row in old_rows}
    if len(old) != len(old_rows):
        raise ValueError(f"{label}: duplicate old-reference IDs")
    if set(old) != expected:
        raise ValueError(f"{label}: old-reference cohort mismatch")
    validate_reference_labels(new, old)
    validate_record_values(list(new.values()), "new")
    validate_record_values(list(old.values()), "old")
    try:
        parity = validate_old_parity(new, old, expected)
    except ValueError as e:
        raise ValueError(f"{label}: {e}") from e
    return {"new": new, "old": old, "files": files, "parity": parity}, shared_meta


def preflight_all_cells(new_dir, old_dir, split_tasks, old_hashes, frozen_control):
    preflight = {}
    shared_meta = None
    for label, path, short, task in CELLS:
        preflight[label], shared_meta = preflight_cell(new_dir, old_dir, split_tasks, label, path, short, task, shared_meta, old_hashes, frozen_control)
    return preflight, shared_meta


def write_report(out, path):
    with pathlib.Path(path).open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


def event(name):
    m = re.match(r"(S\d+)C\d+(P\d+R\d+A\d+)", name)
    return m.group(1) + m.group(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new_dir", type=pathlib.Path, required=True)
    ap.add_argument("--old_dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--split", type=pathlib.Path, required=True, help="explicit path to the frozen split JSON")
    ap.add_argument("--old_manifest", type=pathlib.Path, required=True, help="frozen aggregate for old heldout JSONL hashes")
    ap.add_argument("--control", type=pathlib.Path, required=True, help="frozen attention-high control artifact")
    a = ap.parse_args()
    try:
        validate_split_hash(a.split)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    split = json.loads(a.split.read_text())["tasks"]
    # Phase 1: validate all four full cohorts, labels, frozen metadata, finite records and old-reference parity.
    # No endpoint arrays or inferential statistics are calculated until this loop succeeds for every cell.
    try:
        raw_control = a.control.read_bytes()
        if hashlib.sha256(raw_control).hexdigest() != PINNED_CONTROL_SHA256:
            raise ValueError("frozen control artifact SHA-256 mismatch")
        frozen_control = json.loads(raw_control)
        old_hashes = validate_old_manifest(a.old_manifest)
        preflight, shared_meta = preflight_all_cells(a.new_dir, a.old_dir, split, old_hashes, frozen_control)
    except (ValueError, KeyError, OSError) as e:
        raise SystemExit(str(e)) from e

    # Phase 2: calculate endpoints only from the completely preflighted cohort set.
    out = {"schema": "attention_control_v1", "status": "post-hoc secondary analysis on the already-unblinded test split", "cells": {}}
    for label, path, short, task in CELLS:
        ready = preflight[label]
        new, old, files, parity = ready["new"], ready["old"], ready["files"], ready["parity"]
        videos = sorted(new)
        dev_of = lambda key: np.array([abs(new[v]["d"][key]) for v in videos])
        x = dev_of("restore_attn") - dev_of("restore_top10")
        random_dev = np.array([np.mean([abs(old[v]["d"][f"restore_lm{i}"]) for i in range(10)]) for v in videos])
        base = np.array([new[v]["base_margin"] for v in videos])
        changed = lambda key: int(sum((new[v]["base_margin"] + new[v]["d"][key] > 0) != (new[v]["base_margin"] > 0) for v in videos))
        cell = {
            "n": len(videos), "files": files, "max_parity_abs_error_nat": float(parity),
            "mean_abs_shift_nat": {"full": float(dev_of("full").mean()), "restore_top10": float(dev_of("restore_top10").mean()),
                                   "restore_attn": float(dev_of("restore_attn").mean()), "restore_random_mean10": float(random_dev.mean()),
                                   "block_attn_only": float(dev_of("block_attn").mean())},
            "contrast_attn_minus_top10_nat": float(x.mean()), "bootstrap95": video_boot_ci(x),
            "paired_t_p_raw": float(stats.ttest_1samp(x, 0).pvalue), "d_z": float(x.mean() / x.std(ddof=1)),
            "descriptive_random_minus_attn_nat": float((random_dev - dev_of("restore_attn")).mean()),
            "descriptive_random_minus_attn_bootstrap95": video_boot_ci(random_dev - dev_of("restore_attn")),
            "answers_changed": {k: changed(k) for k in ("full", "restore_top10", "restore_attn", "block_attn")},
            "n_normal_correct": int((base > 0).sum()),
        }
        if short == "AA":
            groups = {}
            for v, value in zip(videos, x):
                groups.setdefault(event(v), []).append(value)
            g = list(groups.values())
            rng = np.random.default_rng(0)
            boot = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(10000)]
            cell["performance_cluster_sensitivity"] = {
                "performances": len(g), "bootstrap95": [float(np.percentile(boot, q)) for q in (2.5, 97.5)],
                "performance_mean_t_p_unadjusted": float(stats.ttest_1samp([np.mean(z) for z in g], 0).pvalue)}
        out["cells"][label] = cell
    adjusted = holm([out["cells"][c[0]]["paired_t_p_raw"] for c in CELLS])
    for (label, *_), p in zip(CELLS, adjusted):
        cell = out["cells"][label]
        cell["holm4_p"] = float(p)
        cell["top10_better_than_attention_control"] = bool(p < 0.05 and cell["bootstrap95"][0] > 0)
    write_report(out, a.out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "files"} for k, v in out["cells"].items()}, indent=1))


if __name__ == "__main__":
    main()
