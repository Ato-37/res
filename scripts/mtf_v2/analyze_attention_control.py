#!/usr/bin/env python3
"""Analysis fixed before running: experiments/2026-12-05_attention_control_plan.md.

Per video: contrast = |d restore_attn| - |d restore_top10| (positive: the frozen top 10 stays closer to the normal margin).
Mean, video bootstrap 95% (20000, seed 0), paired t, Holm over the four cells. Parity against the stored held-out runs.
Usage: analyze_attention_control.py --new_dir DIR --old_dir DIR --out FILE.json
"""
import argparse, glob, hashlib, json, pathlib, re
import numpy as np
from scipy import stats
from analyze_frozen_heldout import TEST_NAMES, holm, read_jsonl, video_boot_ci

CELLS = (("q2l-AA", "q2l", "AA", "Action Antonym"), ("q2l-ST", "q2l", "ST", "Scene Transition"),
         ("v2q-AA", "v2q", "AA", "Action Antonym"), ("v2q-ST", "v2q", "ST", "Scene Transition"))
PARITY_ATOL = 0.01


def event(name):
    m = re.match(r"(S\d+)C\d+(P\d+R\d+A\d+)", name)
    return m.group(1) + m.group(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new_dir", type=pathlib.Path, required=True)
    ap.add_argument("--old_dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    repo = pathlib.Path(__file__).resolve().parents[2]
    split = json.loads((repo / "scripts/mtf_v2/tvbench_split_v1.json").read_text())["tasks"]
    out = {"schema": "attention_control_v1", "status": "post-hoc secondary analysis on the already-unblinded test split", "cells": {}}
    for label, path, short, task in CELLS:
        new, files = {}, []
        for f in sorted(glob.glob(str(a.new_dir / f"{path}_{short}_attn*.jsonl"))):
            meta, rows = read_jsonl(pathlib.Path(f))
            if meta["part"] != "test" or meta["task"] != task or meta["pair"] != f"{path}:Action Antonym":
                raise SystemExit(f"{label}: metadata mismatch")
            files.append({"name": pathlib.Path(f).name, "sha256": hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()})
            for r in rows:
                if r["video"] in new:
                    raise SystemExit(f"{label}: duplicate video")
                new[r["video"]] = r
        if set(new) != set(split[task]["test"]):
            raise SystemExit(f"{label}: incomplete cohort {len(new)}/{len(split[task]['test'])}")
        old = {r["video"]: r for name in TEST_NAMES[label] for r in read_jsonl(a.old_dir / name)[1]}
        videos = sorted(new)
        parity = max(max(abs(new[v]["base_margin"] - old[v]["base_margin"]),
                         abs(new[v]["d"]["full"] - old[v]["d"]["full"]),
                         abs(new[v]["d"]["restore_top10"] - old[v]["d"]["restore_top10"])) for v in videos)
        if parity > PARITY_ATOL:
            raise SystemExit(f"{label}: parity failure {parity}")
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
    with a.out.open("x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "files"} for k, v in out["cells"].items()}, indent=1))


if __name__ == "__main__":
    main()
