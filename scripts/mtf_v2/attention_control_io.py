"""Small fail-closed IO validators shared by the attention-control runner/tests."""
import json
import math
from pathlib import Path

RESUME_META_KEYS = (
    "script", "part", "mode", "pair", "task", "top", "control", "control_sha256",
    "selection_sha256", "model_config_sha256", "model_id", "seed", "rand_seed", "lm_sets",
    "n_random", "num_frames", "pooling_shape", "force_eager", "fp32_readout",
    "split_sha256", "torch", "gpu", "readout", "skip_n", "n_per_task",
)
REQUIRED_D_KEYS = ("full", "restore_top10", "restore_attn", "block_attn")


def load_done_from(paths, current_meta, cohort):
    """Validate every source file and return its unique, in-cohort completed IDs."""
    cohort = set(cohort)
    done = set()
    for path in paths:
        raw = Path(path).read_bytes()
        if not raw.endswith(b"\n"):
            raise ValueError(f"{path}: source must end with newline")
        rows = []
        metas = []
        for no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            try:
                record = json.loads(line)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{no}: invalid JSON") from exc
            if isinstance(record, dict) and isinstance(record.get("meta"), dict):
                if no != 1:
                    raise ValueError(f"{path}:{no}: metadata must be the first record")
                metas.append(record["meta"])
            elif isinstance(record, dict) and "video" in record:
                rows.append(record)
            else:
                raise ValueError(f"{path}:{no}: invalid record shape")
        if len(metas) != 1:
            raise ValueError(f"{path}: expected exactly one metadata record")
        source_meta = metas[0]
        absent = [key for key in RESUME_META_KEYS if key not in source_meta]
        if absent:
            raise ValueError(f"{path}: missing resume metadata: {','.join(absent)}")
        mismatched = [key for key in RESUME_META_KEYS if source_meta[key] != current_meta.get(key)]
        if mismatched:
            raise ValueError(f"{path}: resume metadata mismatch: {','.join(mismatched)}")
        local = set()
        for record in rows:
            video = record["video"]
            if not isinstance(video, str) or video in local or video in done:
                raise ValueError(f"{path}: duplicate/invalid video ID")
            if video not in cohort:
                raise ValueError(f"{path}: video outside current cohort")
            local.add(video)
            if type(record.get("n_options")) is not int or record["n_options"] != 2:
                raise ValueError(f"{path}: invalid n_options")
            if type(record.get("gold_index")) is not int or record["gold_index"] not in (0, 1):
                raise ValueError(f"{path}: invalid gold_index")
            try:
                base = float(record["base_margin"])
                d = record["d"]
                values = [float(d[key]) for key in REQUIRED_D_KEYS]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}: incomplete/non-numeric result row") from exc
            if not all(math.isfinite(value) for value in [base, *values]):
                raise ValueError(f"{path}: nonfinite result value")
        done.update(local)
    return done


def write_run_header(path, meta):
    """Create output exclusively and write the provenance header."""
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"meta": meta}) + "\n")


def abort_missing_video(video):
    raise SystemExit(f"MISSING required video {video}; aborting with nonzero status")
