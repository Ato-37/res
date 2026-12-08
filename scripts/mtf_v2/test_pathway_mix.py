import torch
from pathway_mix_masks import region, alloc, mix_keep_masks


def test_alloc():
    assert sum(alloc(7, [3, 5, 9])) == 7 and all(a <= w for a, w in zip(alloc(17, [3, 5, 9]), [3, 5, 9]))


def test_mix_keeps_total_share_and_outside():
    n, vs = 60, 10
    tri = torch.tril(torch.ones(n, n, dtype=torch.bool)); R = region(n, vs)
    g = torch.Generator().manual_seed(1)
    eff = [tri.clone(), tri & (torch.rand(n, n, generator=g) < 0.15), tri & (torch.rand(n, n, generator=g) < 0.15), tri & (torch.rand(n, n, generator=g) < 0.1)]
    mix = mix_keep_masks(eff, R, 30 / 42, lambda l: torch.Generator().manual_seed(l))
    assert sum(int(m.sum()) for m in mix) == sum(int(e.sum()) for e in eff)
    kept_e = sum(int((m & e & R).sum()) for m, e in zip(mix, eff)); total_e = sum(int((e & R).sum()) for e in eff)
    assert abs(kept_e - total_e * 30 / 42) <= 1
    assert all(bool(((m & ~R) == (e & ~R)).all()) and not bool((m & ~tri).any()) for m, e in zip(mix, eff))
    again = mix_keep_masks(eff, R, 30 / 42, lambda l: torch.Generator().manual_seed(l))
    assert all(torch.equal(a, b) for a, b in zip(mix, again))


if __name__ == "__main__":
    test_alloc(); test_mix_keeps_total_share_and_outside(); print("2 tests passed")
