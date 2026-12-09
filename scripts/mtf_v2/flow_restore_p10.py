"""Multiple-choice (mc) vs free-form (ff) on the SAME videos with the SAME interventions and endpoint.
Protocol for these three tasks: experiments/2026-12-08_more_tasks_protocol.md.

Formats: mc = official eval_mvbench prompt with options + "Best option:(" (as flow_attention_control.py);
         ff = eval_mvbench_open_ended prompt without options + the dataset's forced answer prefix.
Cells (path / layers / head set): q2l (15-24, multiple-choice-selected), v2q (5-19, multiple-choice-selected),
         v2l (9-23, free-form-selected). The path's text side is the question field in both formats (mc: stem+options).
Conditions per cell: full, restore_top10, restore_lm0..9, restore_attn.
Endpoint: log p of the format's own normal top-1 first token (lpt). mc also stores the gold-foil letter margin (m) for parity.
Usage: flow_format_compare.py --out OUT.jsonl --part dev|test --task "Action Antonym" [--n 0] [--done_from A,B]
"""
import sys, os, json, argparse, time, hashlib, subprocess
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from open_ended_io import RANGES, matched_random_sets, restore_set, by_layer, gold_foil, first_token_pair

TASKS = ("Action Antonym", "Scene Transition", "Action Sequence", "Moving Direction", "Object Count")  # variant of flow_format_compare_tasks.py: test only, q2l only, mc only; conditions normal/full/restore_top10 (AA10, parity)/restore_P10 (pooled-selected heads)
PINNED = {"split": "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d",
          "mc_sets": "426f1ad1b3958b3def9691481e10a6af7cd3c619204330ea2e89eb9dc7cedb71"}
ap = argparse.ArgumentParser()
ap.add_argument("--p10", required=True, help="select_pooled.py output JSON; its P10 list is the new head set"); ap.add_argument("--out", required=True); ap.add_argument("--part", choices=["test"], required=True); ap.add_argument("--task", choices=TASKS, required=True)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--skip_n", type=int, default=30, help="dev only: the first 30 dev videos selected the heads")
ap.add_argument("--done_from", default="")  # formats/paths fixed: mc; q2l, v2q
ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
ap.add_argument("--mc_sets", default=os.path.join(HERE, "..", "..", "results", "mtf_attention_control_sets_20261205.json"))
ap.add_argument("--v2l_sets", default=os.path.join(HERE, "..", "..", "results", "open_ended_v2l_sets_20261208.json"))
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out): raise SystemExit(f"exists {a.out}")
if sha(a.split) != PINNED["split"] or sha(a.mc_sets) != PINNED["mc_sets"]: raise SystemExit("pinned SHA-256 mismatch; refusing model load")
mc_blob = json.load(open(a.mc_sets)); v2l_blob = json.load(open(a.v2l_sets))["v2l"]
SETS = {p: {"top": [tuple(x) for x in b["top"]], "control": [tuple(x) for x in b["control"]]} for p, b in (("q2l", mc_blob["q2l"]), ("v2q", mc_blob["v2q"]), ("v2l", v2l_blob))}
for p, s in SETS.items():
    assert len(s["top"]) == len(s["control"]) == 10 and not set(s["top"]) & set(s["control"]) and sorted(l for l, _ in s["top"]) == sorted(l for l, _ in s["control"])
    assert all(l in RANGES[p] for l, _ in s["top"])

import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from tasks.eval.mvbench import TVBenchDataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range
from head_mask import install

split = json.load(open(a.split)); pooling = (8, 12, 12)
model, processor, ds_mc = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=pooling, force_eager=True)
DS = {"mc": ds_mc, "ff": TVBenchDataset(num_segments=8, open_ended=True)}
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
H = model.config.text_config.num_attention_heads; target = model.language_model.model; tok = processor.tokenizer; vocab = tok.get_vocab()
encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]
IDX = {f: {d.data_list[i]["data"]["video"]: i for i in reversed(range(len(d.data_list))) if d.data_list[i]["task_type"] == a.task} for f, d in DS.items()}  # first question per video

P10 = [tuple(x) for x in json.load(open(a.p10))["P10"]]; assert len(P10) == 10 and all(l in RANGES["q2l"] for l, _ in P10)
universe = [(l, h) for l in RANGES["q2l"] for h in range(H)]
conds = {"q2l": {"full": universe, "restore_top10": restore_set(universe, SETS["q2l"]["top"]), "restore_P10": restore_set(universe, P10)}}

vids = split["tasks"][a.task][a.part][a.skip_n if a.part == "dev" else 0:]
if a.n: vids = vids[:a.n]
meta = {"script": "flow_restore_p10.py", "p10": [list(x) for x in P10], "p10_file_sha256": sha(a.p10), "part": a.part, "task": a.task, "skip_n": a.skip_n if a.part == "dev" else 0, "n": a.n,
        "sets": {p: {k: [list(x) for x in v] for k, v in s.items()} for p, s in SETS.items()}, "mc_sets_sha256": sha(a.mc_sets), "v2l_sets_sha256": sha(a.v2l_sets),
        "split_sha256": sha(a.split), "script_sha256": sha(os.path.abspath(__file__)), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")), "readout": "fp32_lm_head",
        "rand_seed": 777, "n_random": 10, "num_frames": 8, "pooling_shape": list(pooling), "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "gpu": torch.cuda.get_device_name(0), "cohort": vids}
done = set()
for p in [x for x in a.done_from.split(",") if x]:
    lines = open(p).read().split("\n"); m0 = json.loads(lines[0])["meta"]
    for k in ("script", "part", "task", "sets", "split_sha256", "script_sha256", "model_config_sha256", "readout", "torch", "gpu"):
        if m0[k] != meta[k]: raise SystemExit(f"done_from meta mismatch on {k}")
    for line in lines[1:]:
        try: done.add(json.loads(line)["video"])
        except (ValueError, KeyError): pass
fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644); fo = os.fdopen(fd, "w"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

def prepare(fmt, vid):
    ex = DS[fmt][IDX[fmt][vid]]
    conv = conv_templates["eval_mvbench" if fmt == "mc" else "eval_mvbench_open_ended"].copy()
    if fmt == "mc":
        conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    else:
        conv.user_query(ex["question"], None, None, is_mm=True); conv.assistant_response(ex["answer_prompt"])
    prompt = conv.get_prompt(); pair = None
    if fmt == "mc":
        letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]
        pair = ([vocab[gt]], [vocab[x] for x in letters if x != gt])
    else:
        try:  # secondary, descriptive only; undefined when both answers start with the same token
            gold, foil = gold_foil({"answer": ex["answer"], "candidates": ex["candidates"]}); g, f = first_token_pair(encode, prompt, gold, foil); pair = ([g], [f])
        except ValueError: pass
    inputs = processor(text=prompt, images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == model.config.image_token_index)[0].item(); nvis = 8 * 144
    vision = list(range(ph, ph + nvis)); n = ids.shape[0] + nvis - 1; last = n - 1
    s, e = find_token_range(tok, ids, ex["question"]); q = [x + nvis - 1 for x in range(s, e)]
    assert q[0] >= ph + nvis and q[-1] < last
    mk = lambda rows, keys: precompute_attention_masks(n, 1, [rows], [keys], model.dtype, model.device)
    return {"inputs": inputs, "pair": pair, "n": n, "nq": len(q), "block": {"v2q": mk(q, vision), "q2l": mk([last], q), "v2l": mk([last], vision)},
            "causal": precompute_attention_masks(n, 1, [], [], model.dtype, model.device)}

@torch.no_grad()
def forward(c, path=None, blocked=None):
    torch.cuda.empty_cache()
    masks = {}
    if blocked:
        for l, hs in by_layer(blocked).items():
            if len(hs) == H: masks[l] = c["block"][path]
            else:
                m = c["causal"].expand(1, H, c["n"], c["n"]).clone(); m[:, hs] = c["block"][path]; masks[l] = m
    undo = install(target.layers, masks) if masks else (lambda: None)
    try: out = model(**c["inputs"], use_cache=False)
    finally: undo()
    return torch.log_softmax(out.logits[0, -1].float(), 0)

def read(c, lp, tgt):
    r = {"lpt": float(lp[tgt]), "top1": int(lp.argmax())}
    if c["pair"]: r["m"] = float(lp[c["pair"][0][0]] - lp[c["pair"][1]].max())
    return r

t0 = time.time()
for i, vid in enumerate(vids):
    if i % 2 == 0: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)
    if vid in done: continue
    rec = {"video": vid, "task": a.task, "fmt": {}}
    for fmt in ("mc",):
        c = prepare(fmt, vid); lp = forward(c); tgt = int(lp.argmax()); top2 = lp.topk(2).values
        out = {"tgt": tgt, "tgt_text": tok.decode([tgt]), "p_normal": float(lp[tgt].exp()), "gap12": float(top2[0] - top2[1]), "n_question_tokens": c["nq"], "normal": read(c, lp, tgt), "cells": {}}
        for path, cs in conds.items():
            out["cells"][path] = {name: read(c, forward(c, path, blocked), tgt) for name, blocked in cs.items()}
        rec["fmt"][fmt] = out; del c
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {i+1}/{len(vids)} done", flush=True)
fo.close(); print("done", time.time() - t0)
