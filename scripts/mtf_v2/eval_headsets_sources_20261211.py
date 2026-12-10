"""Existing AA10 (q2l) outputs that define the paired evaluation pools (same files as build_dec10_balanced_figure.py; Action Antonym test only).
Order of TASKS = run order: the primary task (Moving Direction) first."""
import hashlib, json
from pathlib import Path

H, M, X = "heldout_20261203/", "more_tasks_20261208/", "extra_cohort_20261210/"
SOURCES = {  # task: (format, files, expected number of videos)
    "Moving Direction": ("mc", [M + "test_MD.jsonl", M + "test_MD_resume_20261209.jsonl", X + "dev31_MD.jsonl"], 202),
    "Scene Transition": ("knock", [H + "q2l_ST_resume20261204.jsonl", X + "dev_ST_all99_q2l.jsonl"], 185),
    "Action Antonym": ("knock", [H + "q2l_AA.jsonl", H + "q2l_AA_resume20261204.jsonl"], 134),
    "Action Sequence": ("mc", [M + "test_AS.jsonl", X + "dev31_AS.jsonl"], 306),
    "Object Count": ("mc", [M + "test_OC.jsonl", M + "test_OC_resume_20261209.jsonl", X + "dev31_OC.jsonl", X + "dev1_30_OC.jsonl"], 147),
}
TASKS = tuple(SOURCES)


def agree_existing(fmt, rec, key):
    """Same answer as the original answer, from an existing AA10 record."""
    if fmt == "knock":
        return (rec["base_margin"] > 0) == (rec["base_margin"] + rec["d"][key] > 0)
    mc = rec["fmt"]["mc"]
    return mc["cells"]["q2l"][key]["top1"] == mc["normal"]["top1"]


def agree_new(fmt, rec, key):
    """Same convention applied to a record of flow_eval_headsets_20261211.py."""
    if fmt == "knock":
        return (rec["normal"]["m"] > 0) == (rec["cells"][key]["m"] > 0)
    return rec["cells"][key]["top1"] == rec["normal"]["top1"]


def load_sources(outputs):
    out, sha = {}, {}
    for task, (_, files, n) in SOURCES.items():
        pool = {}
        for f in files:
            p = Path(outputs) / f
            sha[f] = hashlib.sha256(p.read_bytes()).hexdigest()
            for line in p.read_text().splitlines()[1:]:
                if line.strip():
                    r = json.loads(line)
                    assert r["video"] not in pool, (task, "duplicate video")
                    pool[r["video"]] = r
        assert len(pool) == n, (task, len(pool), n)
        out[task] = pool
    return out, sha
