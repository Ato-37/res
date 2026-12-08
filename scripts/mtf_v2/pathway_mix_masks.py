"""Pure mask helpers for the effective-pathway mix experiment (CPU-testable). Keep-masks are boolean [n,n]; True = attention allowed.
Region R = rows >= vs and cols >= vs (the official random control only blocks inside R); edges outside R are never resampled."""
import torch


def region(n, vs, device="cpu"):
    r = torch.zeros(n, n, dtype=torch.bool, device=device); r[vs:, vs:] = True
    return r & torch.tril(torch.ones(n, n, dtype=torch.bool, device=device))


def alloc(total, weights):
    """Split integer `total` proportionally to integer `weights` (largest remainder), never exceeding a weight."""
    s = sum(weights); assert 0 <= total <= s
    base = [total * w // s for w in weights]
    order = sorted(range(len(weights)), key=lambda i: -(total * weights[i] % s))
    for i in order[: total - sum(base)]:
        base[i] += 1
    return base


def pick(candidates, k, gen):
    """candidates: bool [n,n]; return a bool [n,n] with exactly k of them chosen uniformly."""
    idx = candidates.flatten().nonzero(as_tuple=True)[0]
    sel = idx[torch.randperm(idx.numel(), generator=gen, device=idx.device)[:k]]
    out = torch.zeros(candidates.numel(), dtype=torch.bool, device=candidates.device); out[sel] = True
    return out.view_as(candidates)


def mix_keep_masks(eff, R, share, gen_for_layer):
    """eff: list (per layer) of bool keep-masks of the effective pathway. Of ALL kept edges (K, pooled over layers), a fraction
    `share` stays from the effective pathway and (1-share) is replaced by random non-effective edges of R; the removed edges
    are taken from the effective edges inside R (edges outside R are always kept and count toward the effective part)."""
    E = [e & R for e in eff]; N = [R & ~e for e in eff]
    ne = [int(x.sum()) for x in E]; nn = [int(x.sum()) for x in N]
    swap = round((1 - share) * sum(int(e.sum()) for e in eff))
    from_e = alloc(sum(ne) - swap, ne); from_n = alloc(swap, nn)
    out = []
    for l, e in enumerate(eff):
        g = gen_for_layer(l)
        out.append((e & ~R) | pick(E[l], from_e[l], g) | pick(N[l], from_n[l], g))
    return out
