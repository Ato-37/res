"""CPU check: per-head contributions sum to o_proj output; lens score is shift/scale invariant per head."""
import torch, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from flow_logit_lens_heads import head_contrib, lens_scores
torch.manual_seed(0)
H, d, D, V = 4, 8, 32, 50
W = torch.randn(D, H * d); x = torch.randn(H * d)
c = head_contrib(x, W, H, d)
assert torch.allclose(c.sum(0), W @ x, atol=1e-5)
lm = torch.randn(V, D); nw = torch.ones(D)
s, logits = lens_scores(c, 2.0, nw, lm, [1, 5, 7])
assert s.shape == (H,) and logits.shape == (H, V)
s2, _ = lens_scores(c, 2.0, nw, lm, list(range(V)))
assert torch.allclose(s2, torch.zeros(H), atol=1e-5)  # bag = whole vocab -> score 0
print("ok")
