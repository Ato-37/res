#!/usr/bin/env python3
"""Post-hoc, CPU-only: can ONE constant shift toward option A explain what restoring the top-10 q2l heads does?

Stored margins only (fixed test, original and swapped option order). m = logit(A) - logit(B); sign(m) is the answer.
Alternative explanation: restore_top10 ~= full_block + s for all videos. s is chosen in-sample to maximise agreement with
the unblocked answer (oracle choice, i.e. favourable to the alternative). Exploratory: planned after results were seen.
Usage: analyze_offset_control.py --outputs ~/external/mtf_v2/outputs --out NEW.json
"""
import argparse, hashlib, json, pathlib
import numpy as np

SETS = {("AA", "original"): ["heldout_20261203/q2l_AA.jsonl", "heldout_20261203/q2l_AA_resume20261204.jsonl"],
        ("ST", "original"): ["heldout_20261203/q2l_ST_resume20261204.jsonl"],
        ("AA", "swapped"): ["order_swap_20261204/q2l_AA_swap*.jsonl"],
        ("ST", "swapped"): ["order_swap_20261204/q2l_ST_swap*.jsonl"]}
N = {"AA": 134, "ST": 86}


def load(root, patterns):
    rows, hashes = {}, {}
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            for line in p.read_text().splitlines():
                x = json.loads(line)
                if "video" in x:
                    assert x["video"] not in rows, "duplicate video"
                    rows[x["video"]] = x
    return [rows[k] for k in sorted(rows)], hashes


def margins_toward_a(rows, cond):
    sign = np.array([1.0 if r["gold_index"] == 0 else -1.0 for r in rows])
    return sign * np.array([r["base_margin"] + (0.0 if cond is None else r["d"][cond]) for r in rows])


def best_offset(blocked, normal_is_a):
    """Exhaustive search over every distinct decision set a constant shift can produce."""
    v = np.unique(-blocked)
    cands = np.concatenate([[v[0] - 1], (v[:-1] + v[1:]) / 2, [v[-1] + 1]])
    hits = [int(((blocked + s > 0) == normal_is_a).sum()) for s in cands]
    i = int(np.argmax(hits))
    return float(cands[i]), hits[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"exists {a.out}")
    res = {}
    for (task, order), patterns in SETS.items():
        rows, hashes = load(a.outputs, patterns)
        assert len(rows) == N[task], (task, order, len(rows))
        normal, blocked, top = (margins_toward_a(rows, c) for c in (None, "full", "restore_top10"))
        is_a = normal > 0
        s, hit_off = best_offset(blocked, is_a)
        top_ok, off_ok = (top > 0) == is_a, (blocked + s > 0) == is_a
        rng = np.random.default_rng(0)
        diffs = []
        for ix in rng.integers(0, len(rows), (2000, len(rows))):
            diffs.append((top_ok[ix].sum() - best_offset(blocked[ix], is_a[ix])[1]) / len(rows))  # offset refit per resample
        res[f"{task}_{order}"] = {
            "n": len(rows), "normal_chose_A": int(is_a.sum()), "normal_chose_B": int((~is_a).sum()),
            "agree_full_block": int(((blocked > 0) == is_a).sum()), "agree_top10": int(top_ok.sum()),
            "agree_best_constant_shift": hit_off, "best_shift_nat": s,
            "top10_A_recovered": int(top_ok[is_a].sum()), "top10_B_kept": int(top_ok[~is_a].sum()),
            "shift_A_recovered": int(off_ok[is_a].sum()), "shift_B_kept": int(off_ok[~is_a].sum()),
            "top10_minus_shift_agreement": float((top_ok.sum() - hit_off) / len(rows)),
            "bootstrap95": [float(x) for x in np.quantile(diffs, [.025, .975])],
            "corr_blocked_vs_normal": float(np.corrcoef(blocked, normal)[0, 1]),
            "corr_top10_vs_normal": float(np.corrcoef(top, normal)[0, 1]),
            "inputs_sha256": hashes}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print(k, {x: y for x, y in v.items() if x != "inputs_sha256"})


if __name__ == "__main__":
    main()
