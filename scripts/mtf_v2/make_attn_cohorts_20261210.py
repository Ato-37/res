"""Write the per-task video lists used by the equal-N (147) q2l figures, so attention is measured on exactly the same videos.
Selection logic is the same as build_dec10_balanced_figure.py (fixed seed); it is verified against that script's manifest (full / top10 agreement). Usage: --outputs DIR --out NEW_DIR"""
import argparse, json, re
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--outputs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
src = Path(__file__).with_name("build_dec10_balanced_figure.py").read_text()
O = a.outputs; ns = {"O": O, "H": O / "heldout_20261203", "M": O / "more_tasks_20261208", "X": O / "extra_cohort_20261210", "p": None}
exec(src[src.index("SRC = {"):src.index("if a.skip_st")], ns)
man = json.load(open(Path(__file__).parents[2] / "results/figures/balanced_20261210c/balanced_manifest.json"))["stats"]
a.out.mkdir(parents=True, exist_ok=False)
for t, (nc, fmt, files) in ns["SRC"].items():
    pool = {}
    for f in files["q2l"]:
        for line in f.read_text().splitlines()[1:]:
            if line.strip(): r = json.loads(line); pool[r["video"]] = r
    vids = sorted(pool); sel = vids if len(vids) <= 147 else sorted(np.random.RandomState(20261210).permutation(vids)[:147].tolist())
    ok = (lambda r, k: (r["base_margin"] > 0) == (r["base_margin"] + r["d"][k] > 0)) if fmt == "knock" else (lambda r, k: r["fmt"]["mc"]["cells"]["q2l"][k]["top1"] == r["fmt"]["mc"]["normal"]["top1"])
    for k, m in (("full", "full"), ("restore_top10", "top10")): assert abs(100 * np.mean([ok(pool[v], k) for v in sel]) - man[t]["q2l"][m]) < 1e-9, (t, k)
    json.dump(sel, open(a.out / (t.replace(" ", "_") + ".json"), "x")); print(t, len(sel), "matches figure")
