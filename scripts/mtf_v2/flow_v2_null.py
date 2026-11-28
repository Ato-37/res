"""rowmatched_null_mask copied verbatim from flow_v2.py (importing flow_v2 would run its CLI)."""
import torch

def rowmatched_null_mask(ntoks, num_heads, ph, nvis, nfr, dtype, device, gen=None):
    """Null with the real block's per-row budget: each vision query row in frame f blocks the same number (144*f) of keys as the real
    cross-frame block, but chosen at random among that row's strictly-earlier vision keys (self cell never blocked)."""
    per = nvis // nfr
    cnt = (torch.arange(nvis, device=device) // per) * per                      # keys blocked per row = real count
    sc = torch.rand(nvis, nvis, device=device, generator=gen)
    allowed = torch.tril(torch.ones(nvis, nvis, device=device, dtype=torch.bool), diagonal=-1)
    sc = sc.masked_fill(~allowed, 2.0)                                          # disallowed cells rank last
    rank = sc.argsort(1).argsort(1)
    blk = (rank < cnt[:, None]) & allowed
    m = torch.tril(torch.ones((ntoks, ntoks), dtype=torch.uint8, device=device))
    m[ph:ph + nvis, ph:ph + nvis][blk] = 0
    return ((1.0 - m.unsqueeze(0).unsqueeze(0).expand(-1, num_heads, -1, -1).to(dtype)) * torch.finfo(dtype).min), int(blk.sum())
