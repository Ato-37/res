"""Pure mask helpers for the effective-pathway SEPARATION experiment (CPU-testable). All masks are boolean [n,n]; True = attention allowed.
E_l: effective-pathway keep mask of layer l; T[k][l]: the cells of E_l that belong to pathway type k (IF frame->frame, VQ video->question, QL question->last).
Null edges are drawn per layer, same count as the removed typed edges, from the untyped edges of E_l inside region R (diagonal and edges outside R never removed)."""
import torch


def typed_cells(E, blocked_by_type):
    """E: list of per-layer keep masks; blocked_by_type: {k: bool [n,n] cells that type k would block}. Returns {k: [per-layer cells of E of type k]}."""
    return {k: [e & b for e in E] for k, b in blocked_by_type.items()}


def remove(E, drop):
    return [e & ~d for e, d in zip(E, drop)]


def null_cells(E, T, R, types, count_of, gen_for_layer):
    """Per layer: choose count_of[l] cells uniformly from E_l & R & ~(any typed cell) & ~diagonal; returns (cells, shortfall per layer = requested - drawn)."""
    n = E[0].shape[0]; diag = torch.eye(n, dtype=torch.bool, device=E[0].device); out, short = [], []
    for l, e in enumerate(E):
        typed = torch.zeros_like(e)
        for k in T: typed |= T[k][l]
        cand = e & R & ~typed & ~diag; idx = cand.flatten().nonzero(as_tuple=True)[0]; k_ = min(int(count_of[l]), idx.numel())
        sel = idx[torch.randperm(idx.numel(), generator=gen_for_layer(l), device=idx.device)[:k_]]
        c = torch.zeros(cand.numel(), dtype=torch.bool, device=e.device); c[sel] = True; out.append(c.view_as(cand)); short.append(int(count_of[l]) - k_)
    return out, short


def union(cells_list):
    out = [torch.zeros_like(c) for c in cells_list[0]]
    for cells in cells_list:
        out = [o | c for o, c in zip(out, cells)]
    return out
