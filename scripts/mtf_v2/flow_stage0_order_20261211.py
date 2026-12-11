"""Stage 0 (remaining part) of experiments/2026-12-11_stage0_protocol.md: frozen AA10, path q2l, option CONTENT order changed (labels stay).
Tasks AA/ST/AS/OC, same videos as the AA10 evaluation (Action Antonym test only). 2 options: reversed; 4 options: cyclic shift by 2.
Conditions: normal, full, restore_top10, restore_attn, restore_lm0..9, block_top10, block_attn, block_lm0..2.
--order original is the parity check against the existing outputs.
Usage: flow_stage0_order_20261211.py --out OUT.jsonl [--order changed|original] [--n N per task] [--resume]"""
import sys, os, json, argparse, time, hashlib, subprocess
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from open_ended_io import RANGES, matched_random_sets, restore_set, by_layer
from eval_headsets_sources_20261211 import TASKS, load_sources

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=0); ap.add_argument("--resume", action="store_true")
ap.add_argument("--order", choices=["changed", "original"], default="changed")
ap.add_argument("--outputs", default=os.path.expanduser("~/external/mtf_v2/outputs"))
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out}")
R = os.path.join(HERE, "..", "..", "results")
sets_file = os.path.join(R, "mtf_attention_control_sets_20261205.json")
assert sha(sets_file) == "426f1ad1b3958b3def9691481e10a6af7cd3c619204330ea2e89eb9dc7cedb71"
blob = json.load(open(sets_file))["q2l"]
SETS = {"top10": [tuple(x) for x in blob["top"]], "attn": [tuple(x) for x in blob["control"]]}
assert all(len(set(s)) == 10 and all(l in RANGES["q2l"] for l, _ in s) for s in SETS.values()) and not set(SETS["top10"]) & set(SETS["attn"])
existing, source_sha = load_sources(a.outputs)
TASKS = ("Action Sequence", "Object Count", "Action Antonym", "Scene Transition")
cohort = [(t, v) for t in TASKS for v in (list(existing[t])[:a.n] if a.n else list(existing[t]))]

import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range
from head_mask import install

pooling = (8, 12, 12)
model, processor, ds_mc = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=pooling, force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
H = model.config.text_config.num_attention_heads; target = model.language_model.model; tok = processor.tokenizer; vocab = tok.get_vocab()
encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]
IDX = {t: {ds_mc.data_list[i]["data"]["video"]: i for i in reversed(range(len(ds_mc.data_list))) if ds_mc.data_list[i]["task_type"] == t} for t in TASKS}  # first question per video, as in the AA10 runs

universe = [(l, h) for l in RANGES["q2l"] for h in range(H)]
lm = matched_random_sets(SETS["top10"], H, 10, 777)
conds = {"full": universe, **{f"restore_{k}": restore_set(universe, s) for k, s in SETS.items()}}
conds.update({f"restore_lm{i}": restore_set(universe, r) for i, r in enumerate(lm)})
conds.update({f"block_{k}": s for k, s in SETS.items()}); conds.update({f"block_lm{i}": r for i, r in enumerate(lm[:3])})
meta = {"script": "flow_stage0_order_20261211.py", "path": "q2l", "order": a.order, "n_per_task": a.n, "sets": {k: [list(x) for x in v] for k, v in SETS.items()},
        "sets_sha256": sha(sets_file), "lm_sets": [[list(x) for x in r] for r in lm], "source_sha256": source_sha,
        "script_sha256": sha(os.path.abspath(__file__)), "sources_py_sha256": sha(os.path.join(HERE, "eval_headsets_sources_20261211.py")),
        "model_config_sha256": sha(os.path.join(a.model_path, "config.json")), "readout": "fp32_lm_head", "rand_seed": 777, "num_frames": 8, "pooling_shape": list(pooling),
        "torch": torch.__version__, "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(0), "cohort": [list(x) for x in cohort]}
done = set()
if a.resume and os.path.exists(a.out):
    lines = open(a.out).read().split("\n")
    if json.loads(lines[0])["meta"] != json.loads(json.dumps(meta)): raise SystemExit("resume meta mismatch")
    good = [lines[0]]
    for line in lines[1:]:
        try: r = json.loads(line); done.add((r["task"], r["video"])); good.append(line)
        except (ValueError, KeyError): pass
    with open(a.out + ".tmp", "w") as f: f.write("\n".join(good) + "\n")
    os.replace(a.out + ".tmp", a.out); fo = open(a.out, "a")
else:
    fo = open(a.out, "x"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

def prepare(task, vid):
    i = IDX[task][vid]; data = ds_mc.data_list[i]["data"]; orig = data["candidates"]; k = len(orig); assert k in (2, 4)
    order = list(range(k)) if a.order == "original" else ([1, 0] if k == 2 else [2, 3, 0, 1])
    data["candidates"] = [orig[j] for j in order]
    try: ex = ds_mc[i]
    finally: data["candidates"] = orig
    conv = conv_templates["eval_mvbench"].copy(); conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == model.config.image_token_index)[0].item(); nvis = 8 * 144
    n = ids.shape[0] + nvis - 1; last = n - 1
    s, e = find_token_range(tok, ids, ex["question"]); q = [x + nvis - 1 for x in range(s, e)]
    assert q[0] >= ph + nvis and q[-1] < last
    letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]
    return {"gold_pos": letters.index(gt), "inputs": inputs, "n": n, "gold": vocab[gt], "foils": [vocab[x] for x in letters if x != gt],
            "block": precompute_attention_masks(n, 1, [[last]], [q], model.dtype, model.device),
            "causal": precompute_attention_masks(n, 1, [], [], model.dtype, model.device)}

@torch.no_grad()
def forward(c, blocked=None):
    torch.cuda.empty_cache()
    masks = {}
    if blocked:
        for l, hs in by_layer(blocked).items():
            if len(hs) == H: masks[l] = c["block"]
            else:
                m = c["causal"].expand(1, H, c["n"], c["n"]).clone(); m[:, hs] = c["block"]; masks[l] = m
    undo = install(target.layers, masks) if masks else (lambda: None)
    try: out = model(**c["inputs"], use_cache=False)
    finally: undo()
    lp = torch.log_softmax(out.logits[0, -1].float(), 0)
    return {"top1": int(lp.argmax()), "m": float(lp[c["gold"]] - lp[c["foils"]].max())}

t0 = time.time()
for i, (task, vid) in enumerate(cohort):
    if i % 2 == 0: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)
    if (task, vid) in done: continue
    c = prepare(task, vid)
    rec = {"video": vid, "task": task, "gold_pos": c["gold_pos"], "normal": forward(c), "cells": {name: forward(c, b) for name, b in conds.items()}}
    del c
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {i+1}/{len(cohort)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
