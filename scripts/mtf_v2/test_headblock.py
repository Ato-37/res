import torch
from headblock_masks import block_last_row, block_last_row_heads


def test_blocks_only_selected_cells():
    n, H = 12, 4; am = torch.triu(torch.full((n, n), -1e9), 1)[None, None]; last = n - 1; keys = [3, 4, 5]
    out = block_last_row_heads(am, H, [1, 3], last, keys, -1e9)
    assert out.shape == (1, H, n, n) and bool((am == torch.triu(torch.full((n, n), -1e9), 1)[None, None]).all())
    for h in range(H):
        blocked = [j for j in range(n) if out[0, h, last, j] < -1e8 and am[0, 0, last, j] == 0]
        assert blocked == (keys if h in (1, 3) else [])
    assert bool((out[0, :, :last] == am[0, 0, :last]).all())
    allh = block_last_row(am, None, last, keys, -1e9); assert allh.shape == am.shape and all(bool(allh[0, 0, last, j] < -1e8) for j in keys) and bool(allh[0, 0, last, 0] == 0)


if __name__ == "__main__":
    test_blocks_only_selected_cells(); print("1 test passed")

# --- multi-row generalisation (video-swap stage 2)
from headblock_masks import block_rows
def _t_rows():
    n, H = 8, 4; am = torch.zeros(1, 1, n, n); minv = -1e9
    a = block_rows(am, H, [1, 3], [5, 6], [1, 2], minv)
    assert a.shape == (1, H, n, n) and am.sum() == 0
    for h in range(H):
        for r in range(n):
            for c in range(n):
                exp = (h in (1, 3)) and r in (5, 6) and c in (1, 2)
                assert (a[0, h, r, c] == minv) == exp, (h, r, c)
    b = block_rows(am, H, None, [5, 6], [1, 2], minv); assert b.shape == (1, 1, n, n) and (b[0, 0, 5:7, 1:3] == minv).all() and (b == minv).sum() == 4
    assert torch.equal(block_rows(am, H, [2], [7], [3, 4], minv)[0, 2:3], block_last_row_heads(am, H, [2], 7, [3, 4], minv)[0, 2:3])
    assert torch.equal(block_rows(am, H, [], [5], [1], minv), am.expand(1, H, n, n))
_t_rows(); print("multi-row ok")
