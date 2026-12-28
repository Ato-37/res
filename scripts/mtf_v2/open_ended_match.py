"""Rule-based matching of a FREE-GENERATED short answer to the benchmark's candidate answers (no LLM judge). CPU-testable.
Prespecified in experiments/2026-12-28_open_ended_accuracy_plan.md. label in {"gold","foil","other"} (+ index of matched candidate)."""
import re

NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
MIN_BEST, MIN_GAP, EXTRA_WORDS = 0.5, 0.15, 2


def norm(s):
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).split()
    return [NUM.get(w, w) for w in s]


def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b): dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


def scores(gen, cands):
    g = norm(gen); out = []
    for c in cands:
        cw = norm(c); out.append(lcs(g[: len(cw) + EXTRA_WORDS], cw) / max(1, len(cw)))
    return out


def classify(gen, cands, gold_idx):
    """Returns (label, idx|None, scores). Order-sensitive via LCS; ties/low scores -> other."""
    sc = scores(gen, cands); order = sorted(range(len(cands)), key=lambda i: -sc[i]); best, second = sc[order[0]], (sc[order[1]] if len(sc) > 1 else 0.0)
    if best >= MIN_BEST and best - second >= MIN_GAP:
        i = order[0]; return ("gold" if i == gold_idx else "foil"), i, sc
    return "other", None, sc


def prep(task, d):
    """Open-ended answer / candidate texts exactly as the official dataset builds them (tasks/eval/mvbench/__init__.py)."""
    low = lambda s: s.lower()
    if task in ("Action Antonym", "Action Sequence"): return low(d["answer"]), [low(c) for c in d["candidates"]]
    if task == "Moving Direction": return ("right" if "right" in d["answer"] else "left"), ["left", "right"]
    if task == "Object Count": return NUM[d["answer"]], [NUM[c] for c in d["candidates"]]
    if task == "Scene Transition":
        def strip(s):
            s = s.lower()
            for p in ("from the ", "from a ", "from "):
                if s.startswith(p): return s.replace(p, "", 1)
            return s
        return strip(d["answer"]), [strip(c) for c in d["candidates"]]
    raise KeyError(task)
