"""Pure helpers for the free-form (open-ended) extension (plan: experiments/2026-12-07_open_ended_extension_plan.md).
CPU-testable: no model needed. The first generated token after the forced answer prefix plays the role of the MC letter."""
import random
from collections import defaultdict

RANGES = {"v2q": range(5, 20), "q2l": range(15, 25),  # 0-based layers, same as flow_attention_control.py
          "v2l": range(9, 24)}  # free-form only: video -> last; layers 9-23 = union of the 9-layer windows starting 9, 12, 15 that moved the endpoint most (layers_dev20.jsonl, dev)


def gold_foil(item):
    """item: TVBench Action Antonym record with 'answer' (already lower-cased by the official open-ended dataset) and 'candidates'.
    The official dataset lower-cases only `answer`; candidates keep their case, so compare after lower-casing both."""
    gold = item["answer"].lower()
    foils = [c.lower() for c in item["candidates"] if c.lower() != gold]
    if len(foils) != 1:
        raise ValueError(f"expected exactly one foil, got {foils!r} for gold {gold!r}")
    return gold, foils[0]


def first_token_pair(encode, prompt, gold, foil):
    """First token id the model must emit after `prompt` (which ends with the forced answer prefix, no trailing space)
    to start `gold` / `foil`. encode: str -> list[int] without special-token insertion. Raises if the pair is not distinct."""
    base = encode(prompt)
    out = []
    for cand in (gold, foil):
        full = encode(prompt + " " + cand)
        if full[:len(base)] != base or len(full) <= len(base):
            raise ValueError("prompt tokenization is not a prefix of prompt+candidate")
        out.append(full[len(base)])
    if out[0] == out[1]:
        raise ValueError("gold and foil start with the same token")
    return out[0], out[1]


def matched_random_sets(top, H, n_sets, seed):
    """Layer-matched random head sets drawn from non-top heads: identical recipe to flow_attention_control.py (shared RNG across sets)."""
    top = [tuple(x) for x in top]; count = defaultdict(int)
    for l, h in top:
        count[l] += 1
    rr = random.Random(seed)
    return [[(l, h) for l, c in sorted(count.items()) for h in rr.sample([h for h in range(H) if (l, h) not in top], c)] for _ in range(n_sets)]


def restore_set(universe, keep_blocked_out):
    """Heads that stay blocked when `keep_blocked_out` is restored."""
    s = set(map(tuple, keep_blocked_out))
    return [x for x in universe if x not in s]


def by_layer(blocked):
    out = defaultdict(list)
    for l, h in blocked:
        out[l].append(h)
    return {l: sorted(set(hs)) for l, hs in out.items()}


def margin(lp, g, f):
    """lp: log-probabilities over the vocabulary (any indexable). Gold-minus-foil first-token log-odds in nat."""
    return float(lp[g] - lp[f])
