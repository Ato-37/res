"""Pure helpers for pathway-regularization fine-tuning (plan: experiments/2026-12-08_pathway_regularization_training_plan.md).
CPU-testable: no model, no torch. Config: scripts/mtf_v2/configs/pathway_reg_v1.json."""
import hashlib, json, math, random

from open_ended_io import matched_random_sets


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path):
    cfg = json.load(open(path))
    if sha256_file(cfg["split"]) != cfg["split_sha256"]:
        raise ValueError("frozen split SHA-256 mismatch")
    return cfg


def train_monitor_split(split, tasks, salt, digits, exclude_test_videos=False):
    """Dev videos -> (train, monitor) lists of (task, video). Membership by hash, order kept as in the frozen split.
    exclude_test_videos: drop dev items whose video file also appears in the test split of any task (the same file is shared across tasks)."""
    test_vids = {v for t in split["tasks"] for v in split["tasks"][t]["test"]} if exclude_test_videos else set()
    train, monitor = [], []
    for t in tasks:
        for v in split["tasks"][t]["dev"]:
            if v in test_vids:
                continue
            d = hashlib.sha256(f"{salt}|{t}|{v}".encode()).hexdigest()[0]
            (monitor if d in digits else train).append((t, v))
    return train, monitor


def test_items(split, tasks):
    return [(t, v) for t in tasks for v in split["tasks"][t]["test"]]


def blocked_heads(cond, H, control_sets, path="q2l"):
    """Condition spec -> {layer: sorted heads} that get the path block, or {} for no blocking.
    A layer mapped to all H heads uses the single [1,1,n,n] mask."""
    kind = cond["kind"]
    if kind == "none":
        return {}
    if kind == "layers":
        return {l: list(range(H)) for l in cond["layers"]}
    top = [tuple(x) for x in control_sets[path]["top"]]
    if kind == "top10":
        heads = top
    elif kind == "random10":
        heads = matched_random_sets(top, H, cond["set_index"] + 1, cond["rand_seed"])[cond["set_index"]]
    else:
        raise ValueError(kind)
    out = {}
    for l, h in heads:
        out.setdefault(l, []).append(h)
    return {l: sorted(hs) for l, hs in sorted(out.items())}


def epoch_order(n, seed, epoch):
    """Same permutation for every condition (depends only on seed and epoch)."""
    idx = list(range(n))
    random.Random(f"order|{seed}|{epoch}").shuffle(idx)
    return idx


def block_draw(seed, epoch, item_index, p):
    """Bernoulli(p) per (epoch, example), shared across conditions so C1-C4 block the same examples."""
    return random.Random(f"block|{seed}|{epoch}|{item_index}").random() < p


def lr_at(step, total, base, warmup_ratio, min_ratio):
    """Linear warmup then cosine to min_ratio*base (optimizer-step index, 0-based)."""
    warm = max(1, math.ceil(total * warmup_ratio))  # official train.py: ceil(total * warmup_ratio)
    if step < warm:
        return base * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


def n_optimizer_steps(n_items, epochs, grad_accum):
    return epochs * math.ceil(n_items / grad_accum)


def option_order(seed, epoch, item_index, n):
    """Random option permutation for a training example (same for every condition). order[j] = index of the original option shown at position j."""
    idx = list(range(n))
    random.Random(f"opt|{seed}|{epoch}|{item_index}").shuffle(idx)
    return idx


def eval_orders(n):
    """Evaluation orders: 2 options -> original and reversed; otherwise n cyclic shifts (every option occupies every position once). Order 0 is the original."""
    if n == 2:
        return [[0, 1], [1, 0]]
    return [[(j + s) % n for j in range(n)] for s in range(n)]
