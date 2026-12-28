import json, os
from open_ended_match import classify, prep, norm

ROOT = os.path.expanduser("~/external/tvbench_root/json")


def test_basic_and_order_sensitivity():
    assert classify("put on the hat", ["put on a hat/cap.", "take off a hat/cap."], 0)[:2] == ("gold", 0)
    assert classify("take off a hat", ["put on a hat/cap.", "take off a hat/cap."], 0)[:2] == ("foil", 1)
    assert classify("control center to the server room", ["server room to the control center", "control center to the server room"], 0)[:2] == ("foil", 1)
    assert classify("2", ["zero", "three", "one", "two"], 3)[:2] == ("gold", 3)
    assert classify("a banana", ["put on a hat/cap.", "take off a hat/cap."], 0)[0] == "other"
    assert norm("The 3 OBJECTS.") == ["the", "three", "objects"]


def test_gold_and_foil_texts_self_classify_on_real_candidates():
    bad = {}; n = {}
    for f, task in [("action_antonym", "Action Antonym"), ("action_sequence", "Action Sequence"), ("scene_transition", "Scene Transition"), ("moving_direction", "Moving Direction"), ("object_count", "Object Count")]:
        for d in json.load(open(os.path.join(ROOT, f + ".json"))):
            gold, cands = prep(task, d); gi = cands.index(gold)
            for i, c in enumerate(cands):
                lab = classify(c, cands, gi)[0]; n[task] = n.get(task, 0) + 1
                if lab != ("gold" if i == gi else "foil"): bad[task] = bad.get(task, 0) + 1
    print("self-classification failures (unclassifiable candidate pairs):", bad, "of", n)
    assert sum(bad.values()) == 0, bad


if __name__ == "__main__":
    test_basic_and_order_sensitivity(); test_gold_and_foil_texts_self_classify_on_real_candidates(); print("2 tests passed")
