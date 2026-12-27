import torch
from pathway_mix_masks import region
from pathway_sep_masks import typed_cells, remove, null_cells, union


def make(n=60, vs=10):
    tri = torch.tril(torch.ones(n, n, dtype=torch.bool)); R = region(n, vs); g = torch.Generator().manual_seed(2)
    E = [tri & (torch.rand(n, n, generator=g) < p) | torch.eye(n, dtype=torch.bool) for p in (0.9, 0.5, 0.5, 0.3)]
    b = {"IF": torch.zeros(n, n, dtype=torch.bool), "QL": torch.zeros(n, n, dtype=torch.bool)}
    b["IF"][20:30, 10:20] = True; b["QL"][n - 1, 40:50] = True
    return n, R, E, typed_cells(E, b)


def test_typed_subset_and_remove():
    n, R, E, T = make()
    for k in T: assert all(bool((t & ~e).sum() == 0) for t, e in zip(T[k], E))
    ko = remove(E, T["IF"]); assert all(int((a & t).sum()) == 0 for a, t in zip(ko, T["IF"]))
    assert all(int(e.sum()) - int(a.sum()) == int(t.sum()) for e, a, t in zip(E, ko, T["IF"]))


def test_null_matches_count_avoids_typed_and_diag():
    n, R, E, T = make(); cnt = [int(t.sum()) for t in T["IF"]]
    N, short = null_cells(E, T, R, ["IF"], cnt, lambda l: torch.Generator().manual_seed(l))
    for l in range(len(E)):
        assert int(N[l].sum()) == cnt[l] - short[l] and not bool((N[l] & (T["IF"][l] | T["QL"][l])).any()) and not bool((N[l] & torch.eye(n, dtype=torch.bool)).any()) and bool((N[l] & ~E[l]).sum() == 0)
        assert bool((N[l] & ~R).sum() == 0)
    N2, _ = null_cells(E, T, R, ["IF"], cnt, lambda l: torch.Generator().manual_seed(l)); assert all(torch.equal(a, b) for a, b in zip(N, N2))


def test_union_and_only():
    n, R, E, T = make(); u = union([T["IF"], T["QL"]])
    assert all(torch.equal(a, x | y) for a, x, y in zip(u, T["IF"], T["QL"]))
    only_if = remove(E, T["QL"]); assert all(bool((o & T["IF"][l]).sum() == T["IF"][l].sum()) for l, o in enumerate(only_if))


if __name__ == "__main__":
    test_typed_subset_and_remove(); test_null_matches_count_avoids_typed_and_diag(); test_union_and_only(); print("3 tests passed")


def test_swap_preserves_per_layer_count_and_protect():
    from pathway_sep_masks import swap_within_layer
    n, R, E, T = make(); prot = [t | u for t, u in zip(T["IF"], T["QL"])]
    out, req, got = swap_within_layer(E, R, 0.2, prot, lambda l: torch.Generator().manual_seed(l))
    for l in range(len(E)):
        assert int(out[l].sum()) == int(E[l].sum()) and got[l] <= req[l] and bool(((out[l] & prot[l]) == (E[l] & prot[l])).all()) and bool(((out[l] & ~R) == (E[l] & ~R)).all())
        assert int((E[l] & ~out[l]).sum()) == got[l]
    o2, _, _ = swap_within_layer(E, R, 0.2, prot, lambda l: torch.Generator().manual_seed(l)); assert all(torch.equal(a, b) for a, b in zip(out, o2))
    o0, _, g0 = swap_within_layer(E, R, 0.0, None, lambda l: torch.Generator().manual_seed(l)); assert all(torch.equal(a, b) for a, b in zip(o0, E))


test_swap_preserves_per_layer_count_and_protect()
print("swap test passed")
