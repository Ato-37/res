"""CPU-testable helpers for the video-swap evaluation (plan: experiments/2026-12-29_video_swap_plan.md)."""
import random


def pick_negatives(items, k, seed):
    """items: list of dicts {task, video, gold, foil} (lower-cased texts, unique (task, video)).
    For each item i returns k videos j (same task, j != i) whose gold_j == foil_i, chosen with a seeded RNG (sorted pool -> deterministic).
    Items with no eligible j get []. Returns {(task, video): [video_j, ...]}."""
    rng = random.Random(seed); out = {}
    by = {}
    for it in items: by.setdefault((it["task"], it["gold"]), []).append(it["video"])
    for it in sorted(items, key=lambda x: (x["task"], x["video"])):
        pool = sorted(v for v in by.get((it["task"], it["foil"]), []) if v != it["video"])
        out[(it["task"], it["video"])] = rng.sample(pool, min(k, len(pool)))
    return out


def cross_correct(s_ii, s_ij, s_jj, s_ji):
    """2x2 cross-matching: (text i, video i) + (text j, video j) vs the swapped pairing. Both text and video biases cancel. Tie -> 0.5."""
    d = (s_ii + s_jj) - (s_ij + s_ji)
    return 1.0 if d > 0 else 0.5 if d == 0 else 0.0


def one_sided(s_own, s_other):
    d = s_own - s_other
    return 1.0 if d > 0 else 0.5 if d == 0 else 0.0


def boot_ci(per_unit, B=20000, seed=20261229):
    """per_unit: list of per-video means (video = unit). Percentile bootstrap CI of the mean."""
    rng = random.Random(seed); n = len(per_unit)
    ms = sorted(sum(per_unit[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(per_unit) / n, ms[int(.025 * B)], ms[int(.975 * B) - 1]
