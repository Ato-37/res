"""Free-form (open-ended) restoration of the frozen top-10 heads, no answer options in the prompt.
Plan: experiments/2026-12-07_open_ended_extension_plan.md (read it first; analysis is fixed there).

Prompt: official `eval_mvbench_open_ended` conversation + the dataset's forced answer prefix
("The action being performed in the video [regarding the OBJ] is to"). The next token is the free-form answer start.
PRIMARY endpoint (as in Map the Flow App. B.1, no gold label): log p of the model's own normal top-1 first token, per condition (relative % change = (exp(dev)-1)*100).
SECONDARY (descriptive): m = log p(first token of gold) - log p(first token of foil), full-vocabulary log-softmax, fp32 lm_head.
Conditions: normal, full (all path heads in the layer range blocked), restore_top10, restore_lm0..9 (layer-matched random,
same recipe/seed as flow_attention_control.py), restore_attn (attention-high control from the pinned sets file), block_top10.
Optional --gen_tokens: greedy continuation under normal/full/restore_top10 (prefill-only mask, as the official wrapper).
Usage: flow_open_ended.py --out OUT.jsonl --path q2l|v2q --part dev|test --fp32_readout [--n 3] [--gen_tokens 8]
"""
import sys, os, json, argparse, time, hashlib, random
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from open_ended_io import RANGES, gold_foil, first_token_pair, matched_random_sets, restore_set, by_layer, margin

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
ap.add_argument("--sets", default=os.path.join(HERE, "..", "..", "results", "mtf_attention_control_sets_20261205.json"))
ap.add_argument("--path", choices=["q2l", "v2q"], required=True); ap.add_argument("--part", choices=["dev", "test"], default="dev")
ap.add_argument("--skip_n", type=int, default=30, help="first 30 dev videos were the head-selection cohort"); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--scope", choices=["question", "text"], default="question", help="text = question + forced answer-prefix tokens (everything between the video and the last token)")
ap.add_argument("--n_random", type=int, default=10); ap.add_argument("--rand_seed", type=int, default=777); ap.add_argument("--gen_tokens", type=int, default=0)
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fp32_readout", action="store_true"); ap.add_argument("--done_from", default="")
a = ap.parse_args()
PINNED_SPLIT = "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
PINNED_SETS = "426f1ad1b3958b3def9691481e10a6af7cd3c619204330ea2e89eb9dc7cedb71"
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out): raise SystemExit(f"exists {a.out}")
if not a.fp32_readout: raise SystemExit("--fp32_readout is required (bf16 logits quantize margins; never pool readouts)")
if sha(a.split) != PINNED_SPLIT: raise SystemExit("split SHA-256 mismatch; refusing model load")
if sha(a.sets) != PINNED_SETS: raise SystemExit("frozen head-sets SHA-256 mismatch; refusing model load")
blob = json.load(open(a.sets))[a.path]; top = [tuple(x) for x in blob["top"]]; control = [tuple(x) for x in blob["control"]]
assert blob["pair"].startswith(a.path) and len(top) == len(control) == 10 and not set(top) & set(control)

import torch
from collections import defaultdict
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range
from head_mask import install

split = json.load(open(a.split)); pooling = (8, 12, 12)
model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench_open_ended", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=pooling, force_eager=True)
import torch.nn.functional as F
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head"))
assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda hidden, _w=_h.weight: F.linear(hidden.float(), _w.float())
image_token_index = model.config.image_token_index; H = model.config.text_config.num_attention_heads; target = model.language_model.model
tok = processor.tokenizer; enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
idx = [i for i, e in enumerate(dataset.data_list) if e["task_type"] == "Action Antonym"]
universe = [(l, h) for l in RANGES[a.path] for h in range(H)]
lm = matched_random_sets(top, H, a.n_random, a.rand_seed)
conds = {"full": universe, "restore_top10": restore_set(universe, top), "restore_attn": restore_set(universe, control), "block_top10": top}
conds.update({f"restore_lm{i}": restore_set(universe, s) for i, s in enumerate(lm)})
vids = split["tasks"]["Action Antonym"][a.part][a.skip_n if a.part == "dev" else 0:]
if a.n: vids = vids[:a.n]
meta = {"script": "flow_open_ended.py", "path": a.path, "scope": a.scope, "part": a.part, "skip_n": a.skip_n if a.part == "dev" else 0, "n": a.n, "top": top, "control": control,
        "sets_sha256": sha(a.sets), "split_sha256": sha(a.split), "rand_seed": a.rand_seed, "n_random": a.n_random, "lm_sets": lm, "gen_tokens": a.gen_tokens,
        "seed": a.seed, "model_id": "LLaVA-NeXT-7B-Video-FT", "model_config_sha256": sha(os.path.join(a.model_path, "config.json")), "readout": "fp32_lm_head",
        "num_frames": 8, "pooling_shape": list(pooling), "force_eager": True, "conv": "eval_mvbench_open_ended", "ranges": {k: [min(v), max(v)] for k, v in RANGES.items()},
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "host": __import__("socket").gethostname(), "transformers": __import__("transformers").__version__,
        "cohort": vids}
done = set()
for p in [x for x in a.done_from.split(",") if x]:
    rows = [json.loads(l) for l in open(p)]
    m0 = rows[0]["meta"]
    for k in ("script", "path", "scope", "part", "top", "sets_sha256", "split_sha256", "rand_seed", "n_random", "lm_sets", "gen_tokens", "model_config_sha256", "readout", "torch", "gpu", "conv"):
        if m0.get(k) != (json.loads(json.dumps(meta[k])) if k in meta else None): raise SystemExit(f"done_from meta mismatch on {k}")
    done |= {r["video"] for r in rows[1:] if "video" in r}
fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644); fo = os.fdopen(fd, "w")
fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

def build(vid):
    qi = [i for i in idx if dataset.data_list[i]["data"]["video"] == vid]
    ex = dataset[qi[0]]
    conv = conv_templates["eval_mvbench_open_ended"].copy(); conv.user_query(ex["question"], None, None, is_mm=True); conv.assistant_response(ex["answer_prompt"])
    prompt = conv.get_prompt()
    gold, foil = gold_foil({"answer": ex["answer"], "candidates": ex["candidates"]})
    g, f = first_token_pair(enc, prompt, gold, foil)
    inputs = processor(text=prompt, images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == image_token_index)[0].item(); nvis = 8 * 144
    vision = list(range(ph, ph + nvis)); ntoks = ids.shape[0] + nvis - 1; last = ntoks - 1
    s, e = find_token_range(tok, ids, ex["question"]); question = [x + nvis - 1 for x in range(s, e)]
    assert question[0] >= ph + nvis and question[-1] < last
    if a.scope == "text": question = list(range(question[0], last))  # question + options-free answer prefix, up to (excluding) the last token
    block = {"v2q": precompute_attention_masks(ntoks, 1, [question], [vision], model.dtype, model.device),
             "q2l": precompute_attention_masks(ntoks, 1, [[last]], [question], model.dtype, model.device)}[a.path]
    causal = precompute_attention_masks(ntoks, 1, [], [], model.dtype, model.device)
    return {"video": vid, "inputs": inputs, "g": g, "f": f, "gold": gold, "foil": foil, "block": block, "causal": causal, "n": ntoks, "nq": len(question), "tail": prompt[-80:]}

def masks_for(c, blocked):
    out = {}
    for l, hs in by_layer(blocked).items():
        if len(hs) == H: out[l] = c["block"]
        else:
            m = c["causal"].expand(1, H, c["n"], c["n"]).clone(); m[:, hs] = c["block"]; out[l] = m
    return out

@torch.no_grad()
def readout(c, blocked):
    torch.cuda.empty_cache()
    undo = install(target.layers, masks_for(c, blocked)) if blocked else (lambda: None)
    try: out = model(**c["inputs"], use_cache=False)
    finally: undo()
    lp = torch.log_softmax(out.logits[0, -1].float(), 0)
    tgt = c.get("tgt", int(lp.argmax()))  # paper (App. B.1): follow the model's own normal top-1 token; no gold label needed
    return {"m": margin(lp, c["g"], c["f"]), "top1": int(lp.argmax()), "mass": float(lp[[c["g"], c["f"]]].exp().sum()), "tgt": tgt, "lpt": float(lp[tgt])}

@torch.no_grad()
def generate(c, blocked):
    torch.cuda.empty_cache()
    undo = install(target.layers, masks_for(c, blocked)) if blocked else (lambda: None)
    try: out = model.generate(**c["inputs"], do_sample=False, max_new_tokens=a.gen_tokens, num_beams=1)
    finally: undo()
    return tok.decode(out[0, c["inputs"]["input_ids"].shape[1]:] if out.shape[1] > c["inputs"]["input_ids"].shape[1] else out[0], skip_special_tokens=True)

t0 = time.time()
for vid in vids:
    if vid in done: continue
    c = build(vid); base = readout(c, None); c["tgt"] = base["tgt"]
    r = {"video": vid, "gold": c["gold"], "foil": c["foil"], "gtok": c["g"], "ftok": c["f"], "ntoks": c["n"], "n_question_tokens": c["nq"], "prompt_tail": c["tail"],
         "mb": base["m"], "tgt": base["tgt"], "tgt_text": tok.decode([base["tgt"]]), "lpt": {"normal": base["lpt"]}, "top1": {"normal": base["top1"]}, "mass": {"normal": base["mass"]}, "d": {}}
    for name, blocked in conds.items():
        o = readout(c, blocked); r["d"][name] = o["m"]; r["top1"][name] = o["top1"]; r["mass"][name] = o["mass"]; r["lpt"][name] = o["lpt"]
    if a.gen_tokens:
        r["gen"] = {"normal": generate(c, None), "full": generate(c, conds["full"]), "restore_top10": generate(c, conds["restore_top10"])}
    fo.write(json.dumps(r) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {vid} mb {r['mb']:+.2f} full {r['d']['full']:+.2f} top10 {r['d']['restore_top10']:+.2f} lm0 {r['d']['restore_lm0']:+.2f}", flush=True)
fo.close(); print("done", time.time() - t0)
