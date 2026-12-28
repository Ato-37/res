"""CPU-testable helper: per-head block of the last-row -> key cells in an additive attention mask (Map the Flow style head knockout)."""
import torch


def block_last_row(am, heads, last, keys, minval):
    """am: additive mask [1,1,n,n] (causal). heads: None = all heads (mask stays [1,1,n,n]) or a list of head ids (returns [1,H,n,n], other heads unchanged).
    Sets the cells (row `last`, columns `keys`) of the selected heads to minval. Returns a new tensor (am is not modified)."""
    k = torch.as_tensor(keys, device=am.device)
    if heads is None:
        out = am.clone(); out[0, 0, last, k] = minval; return out
    raise ValueError("per-head needs H: use block_last_row_heads")


def block_last_row_heads(am, H, heads, last, keys, minval):
    out = am.expand(1, H, am.shape[-2], am.shape[-1]).clone(); k = torch.as_tensor(keys, device=am.device)
    if len(heads):
        h = torch.as_tensor(sorted(heads), device=am.device); out[0, h[:, None], last, k[None, :]] = minval
    return out
