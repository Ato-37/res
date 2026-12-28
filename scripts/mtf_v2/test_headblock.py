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
