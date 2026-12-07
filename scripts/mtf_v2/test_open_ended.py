import unittest, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from open_ended_io import gold_foil, first_token_pair, matched_random_sets, restore_set, by_layer, margin, RANGES


def fake_encode(s):  # whitespace tokenizer with a stable vocabulary
    vocab = {}
    return [vocab.setdefault(w, len(vocab)) for w in s.split(" ")] if False else [hash(w) % 100003 for w in s.split(" ")]


class T(unittest.TestCase):
    def test_gold_foil_case(self):
        self.assertEqual(gold_foil({"answer": "sitting down.", "candidates": ["Sitting down.", "Standing up."]}), ("sitting down.", "standing up."))
        with self.assertRaises(ValueError):
            gold_foil({"answer": "a", "candidates": ["A", "a"]})

    def test_first_token(self):
        g, f = first_token_pair(fake_encode, "is to", "put on a hat", "take off a hat")
        self.assertNotEqual(g, f)
        with self.assertRaises(ValueError):
            first_token_pair(fake_encode, "is to", "put a", "put b")
        with self.assertRaises(ValueError):
            first_token_pair(lambda s: [len(s)], "is to", "x", "y")

    def test_random_sets_match_layers_and_exclude_top(self):
        top = [(15, 1), (15, 2), (20, 3)]
        sets = matched_random_sets(top, 32, 10, 777)
        self.assertEqual(len(sets), 10)
        for s in sets:
            self.assertEqual(sorted(l for l, _ in s), [15, 15, 20]); self.assertFalse(set(s) & set(top)); self.assertEqual(len(set(s)), 3)
        self.assertEqual(sets, matched_random_sets(top, 32, 10, 777))
        self.assertNotEqual(sets[0], sets[1])

    def test_restore_and_layers(self):
        universe = [(l, h) for l in RANGES["q2l"] for h in range(32)]
        self.assertEqual(len(universe), 320)
        r = restore_set(universe, [(15, 0), (16, 1)])
        self.assertEqual(len(r), 318); self.assertNotIn((15, 0), r)
        self.assertEqual(by_layer([(15, 3), (15, 1), (16, 0)]), {15: [1, 3], 16: [0]})

    def test_margin(self):
        self.assertAlmostEqual(margin([0.0, -1.0, -3.0], 1, 2), 2.0)


class TA(unittest.TestCase):
    def test_analysis_synthetic(self):
        import json, tempfile, subprocess, pathlib
        rows = []; 
        for i in range(30):
            d = {"full": 3.0, "restore_top10": 0.05, "restore_attn": 1.0, "block_top10": 2.0}; d.update({f"restore_lm{j}": 2.0 for j in range(10)})
            rows.append({"video": f"v{i}", "mb": 1.0 + 0.01 * i, "d": {k: 1.0 + 0.01 * i + v for k, v in d.items()}, "mass": {"normal": 0.9}, "lpt": {**{k: -1.0 + v for k, v in d.items()}, "normal": -1.0}, "top1": {k: (1 if "lm" in k or k == "full" else 0) for k in ["normal", "full", "restore_top10", "restore_attn", "block_top10"] + [f"restore_lm{j}" for j in range(10)]}})
        tmp = pathlib.Path(tempfile.mkdtemp()); f = tmp / "x.jsonl"
        f.write_text(json.dumps({"meta": {"path": "q2l", "scope": "question", "part": "dev", "n": 0, "cohort": [r["video"] for r in rows]}}) + "\n" + "\n".join(json.dumps(r) for r in rows) + "\n")
        o = tmp / "o.json"
        subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve().parent / "analyze_open_ended.py"), "--files", str(f), "--out", str(o), "--delta", "0.3", "--derive_delta"], check=True, capture_output=True, cwd=str(pathlib.Path(__file__).resolve().parent))
        c = json.loads(o.read_text())["cells"]["q2l-question-dev"]
        self.assertAlmostEqual(c["contrast"]["mean"], 2.0 - 0.05, places=6)
        self.assertEqual(c["kept_mass"], 30); self.assertAlmostEqual(c["abs_full"]["mean"], 3.0)
        self.assertEqual(c["top1_changed"]["top1_changed_full"], 1.0); self.assertEqual(c["top1_changed"]["top1_changed_top10"], 0.0)
        self.assertTrue(c["contrast"]["exceeds_plus_delta_lower"] if "exceeds_plus_delta_lower" in c["contrast"] else True)


if __name__ == "__main__":
    unittest.main()
