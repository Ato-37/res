"""CPU tests for pathway_reg_lib (no torch). Run: python3 scripts/mtf_v2/test_pathway_reg.py"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); os.chdir(REPO)
from pathway_reg_lib import load_config, train_monitor_split, test_items, blocked_heads, epoch_order, block_draw, lr_at, n_optimizer_steps
from open_ended_io import matched_random_sets

cfg = load_config("scripts/mtf_v2/configs/pathway_reg_v1.json")
split = json.load(open(cfg["split"])); cs = json.load(open(cfg["control_sets"])); H = 32

def test_split():
    tr, mo = train_monitor_split(split, cfg["tasks"], cfg["monitor_salt"], cfg["monitor_hex_digits"])
    dev = [(t, v) for t in cfg["tasks"] for v in split["tasks"][t]["dev"]]
    assert sorted(tr + mo) == sorted(dev) and not set(tr) & set(mo)
    assert 0.12 < len(mo) / len(dev) < 0.26, len(mo) / len(dev)
    te = {v for _, v in test_items(split, cfg["tasks"])}
    assert not te & {v for _, v in dev}
    assert train_monitor_split(split, cfg["tasks"], cfg["monitor_salt"], cfg["monitor_hex_digits"]) == (tr, mo)
    for t in cfg["tasks"]:
        assert any(x[0] == t for x in mo), t

def test_conditions():
    hb = {c: blocked_heads(s, H, cs) for c, s in cfg["conditions"].items()}
    assert hb["C0"] == {}
    assert sorted(hb["C1"]) == list(range(15, 25)) and all(v == list(range(H)) for v in hb["C1"].values())
    assert sorted(hb["C2"]) == list(range(0, 10)) and len(hb["C2"]) == len(hb["C1"])
    top = sorted(tuple(x) for x in cs["q2l"]["top"])
    assert sorted((l, h) for l, hs in hb["C3"].items() for h in hs) == top
    c4 = sorted((l, h) for l, hs in hb["C4"].items() for h in hs)
    assert c4 == sorted(matched_random_sets(top, H, 1, 777)[0])
    assert not set(c4) & set(top) and sorted(l for l, _ in c4) == sorted(l for l, _ in top)

def test_draws_and_schedule():
    assert epoch_order(10, 0, 0) == epoch_order(10, 0, 0) != epoch_order(10, 0, 1)
    assert sorted(epoch_order(50, 0, 1)) == list(range(50))
    frac = sum(block_draw(0, 0, i, 0.5) for i in range(4000)) / 4000
    assert 0.47 < frac < 0.53
    total = n_optimizer_steps(230, 2, 16); assert total == 2 * 15
    lrs = [lr_at(s, total, 2e-5, 0.2, 0.25) for s in range(total)]
    assert abs(max(lrs) - 2e-5) < 1e-12 and lrs[0] < lrs[5]
    assert abs(lr_at(10**6, total, 2e-5, 0.2, 0.25) - 0.25 * 2e-5) < 1e-12
    assert min(lrs) >= 0.25 * 2e-5 - 1e-12 or lrs.index(min(lrs)) == 0

if __name__ == "__main__":
    for f in [test_split, test_conditions, test_draws_and_schedule]:
        f(); print("ok", f.__name__)
    tr, mo = train_monitor_split(split, cfg["tasks"], cfg["monitor_salt"], cfg["monitor_hex_digits"])
    from collections import Counter
    print("train", Counter(t for t, _ in tr), "monitor", Counter(t for t, _ in mo))


def test_orders():
    from pathway_reg_lib import option_order, eval_orders
    for n in (2, 3, 4):
        o = eval_orders(n)
        assert o[0] == list(range(n)) and all(sorted(x) == list(range(n)) for x in o)
        for pos in range(n):
            assert sorted(x[pos] for x in o) == (list(range(n)) if n > 2 else [0, 1]), (n, pos)
        assert option_order(0, 1, 5, n) == option_order(0, 1, 5, n)
        assert sorted(option_order(3, 0, 9, n)) == list(range(n))
    assert len({tuple(option_order(0, 0, i, 4)) for i in range(200)}) > 10
    assert eval_orders(2) == [[0, 1], [1, 0]]
    cfg3 = load_config("scripts/mtf_v2/configs/pathway_reg_v3.json")
    tr, mo = train_monitor_split(split, cfg3["tasks"], cfg3["monitor_salt"], cfg3["monitor_hex_digits"], cfg3["exclude_dev_videos_in_any_test"])
    te = test_items(split, cfg3["tasks"])
    assert len(tr) + len(mo) == 636 and len(te) == 579 and not set(tr) & set(mo)
    assert not {v for _, v in tr + mo} & {v for _, v in te}  # no video file shared between train/monitor and test, across tasks
    assert {t for t, _ in mo} == set(cfg3["tasks"])
    print("v3 train/monitor/test", len(tr), len(mo), len(te))

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "v3":
    test_orders(); print("ok test_orders")
