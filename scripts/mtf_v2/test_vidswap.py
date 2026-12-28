import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vidswap import pick_negatives, cross_correct, one_sided, boot_ci
items = [{"task": "AA", "video": f"v{i}", "gold": g, "foil": f} for i, (g, f) in enumerate([("wear hat", "take off hat")] * 3 + [("take off hat", "wear hat")] * 3)]
n1 = pick_negatives(items, 2, 1); n2 = pick_negatives(items, 2, 1)
assert n1 == n2, "deterministic"
for it in items:
    js = n1[("AA", it["video"])]; assert len(js) == 2 and it["video"] not in js
    for j in js: assert next(x for x in items if x["video"] == j)["gold"] == it["foil"]
assert pick_negatives([{"task": "ST", "video": "a", "gold": "x to y", "foil": "y to x"}], 2, 1)[("ST", "a")] == []
assert cross_correct(-1, -3, -1, -3) == 1.0 and cross_correct(-3, -1, -3, -1) == 0.0 and cross_correct(-1, -1, -1, -1) == 0.5
# text bias cancels: text i is 5 nats more likely on every video, still no signal -> tie
assert cross_correct(-1 + 5, -1 + 5, -1, -1) == 0.5
assert one_sided(-1, -2) == 1.0 and one_sided(-2, -1) == 0.0
m, lo, hi = boot_ci([1.0, 0.0] * 50, B=2000); assert abs(m - .5) < 1e-9 and lo < .5 < hi
print("ok")
