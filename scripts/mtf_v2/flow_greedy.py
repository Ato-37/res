"""[Derived from flow_loo.py: model loading, margin_with, prepare.] Greedy forward selection of restored heads that accounts for interactions.
From the fully blocked q2l path, restore a growing set S: at each step add the candidate c maximising mean over videos of (d(S+c) - d_full) * sign(base_margin) (d = margin change vs no block).
Candidates: top --n_cand heads by the stage-2 re-score (--stage2 jsonl from flow_loo.py --heads_file) or --cand_file (smoke). Resumable (append with --resume). Logs every (step, video, candidate) value.

Original docstring: Per-pathway head leave-one-out on the paper's layer ranges (0-based, official effective_pathway_analysis.py):
v2q = layers 5..19 (question rows x video keys), q2l = 15..24 (last row x question keys), ff = 5..14 (cross-frame vision x vision).
mode gate: block the path in all heads of its range; also the same block with the official 1-head broadcast mask (equality check).
mode loo: block all heads of the range, restore exactly one (layer, head) to the plain causal mask; every head once, nothing is discarded.
Record: d = margin(intervention) - margin(no block)."""
import sys, os, json, argparse, time, hashlib
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
import torch
from collections import defaultdict
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range, find_inter_frame_block_ranges
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_mask import install

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--stage2", default=""); ap.add_argument("--cand_file", default=""); ap.add_argument("--n_cand", type=int, default=20); ap.add_argument("--n_videos", type=int, default=60); ap.add_argument("--steps", type=int, default=10); ap.add_argument("--resume", action="store_true"); ap.add_argument("--task", default="Action Antonym"); ap.add_argument("--split", required=True); ap.add_argument("--part", choices=["dev"], default="dev")
ap.add_argument("--tasks", default="Action Antonym,Scene Transition"); ap.add_argument("--n_per_task", type=int, default=10); ap.add_argument("--skip_n", type=int, default=0)
ap.add_argument("--pairs", default="", help="path:task items separated by ;"); ap.add_argument("--done_from", default=""); ap.add_argument("--heads_file", default="", help="JSON list of [layer, head]: score only these candidate heads (stage-2 re-scoring)"); ap.add_argument("--max_heads", type=int, default=0, help="smoke only")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT"))); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fp32_readout", action="store_true")
a = ap.parse_args()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out} (use --resume to append)")
split = json.load(open(a.split)); pooling = (8, 12, 12)
model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=pooling, force_eager=True)
if a.fp32_readout:
    import torch.nn.functional as F
    _h = None
    for _n, _m in model.named_modules():
        if _n.endswith("lm_head"): _h = _m; break
    assert _h is not None and _h.bias is None and _h.weight.dtype == torch.bfloat16
    _h.forward = lambda hidden, _w=_h.weight: F.linear(hidden.float(), _w.float())
num_layers = model.config.text_config.num_hidden_layers; image_token_index = model.config.image_token_index; mask_heads = 1
vocab = processor.tokenizer.get_vocab(); conv_mode = "eval_mvbench"
idx_by = defaultdict(list)
for i, e in enumerate(dataset.data_list): idx_by[e["task_type"]].append(i)
RANGES = {"v2q": range(5, 20), "q2l": range(15, 25), "ff": range(5, 15)}
H = model.config.text_config.num_attention_heads; target = model.language_model.model
@torch.no_grad()
def margin_with(c, masks):
    torch.cuda.empty_cache()  # keep the allocator under 16 GB (WSL spills to host memory otherwise)
    undo = install(target.layers, masks) if masks else (lambda: None)
    try: out = model(**c["inputs"], use_cache=False)  # no KV cache: avoids spilling past 16 GB
    finally: undo()
    lp = torch.log_softmax(out.logits[0, -1].float(), 0)[[vocab[l] for l in c["letters"]]]
    g = c["letters"].index(c["gt"])
    return (lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max()).item()

def prepare(task, vid):
    qi = [i for i in idx_by[task] if dataset.data_list[i]["data"]["video"] == vid]
    if not qi: return None
    ex = dataset[qi[0]]
    letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]
    conv = conv_templates[conv_mode].copy(); conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == image_token_index)[0].item(); nvis = 8 * 144
    vision = list(range(ph, ph + nvis)); ntoks = ids.shape[0] + nvis - 1; last = ntoks - 1
    s, e = find_token_range(processor.tokenizer, ids, ex["question"]); question = [x + nvis - 1 for x in range(s, e)]
    assert question[0] >= ph + nvis and question[-1] < last
    q_i, k_i = find_inter_frame_block_ranges(vision, num_frames=8, num_vis_one_frame=144, vis_start_id=ph)
    c = {"inputs": inputs, "letters": letters, "gt": gt, "block": {
        "v2q": precompute_attention_masks(ntoks, 1, [question], [vision], model.dtype, model.device),
        "q2l": precompute_attention_masks(ntoks, 1, [[last]], [question], model.dtype, model.device),
        "ff": precompute_attention_masks(ntoks, 1, q_i, k_i, model.dtype, model.device)},
        "causal": precompute_attention_masks(ntoks, 1, [], [], model.dtype, model.device)}
    c["mb"] = margin_with(c, None)
    return c


import numpy as np
PATH = "q2l"; task = a.task
# candidates
if a.cand_file: cand = [tuple(x) for x in json.load(open(a.cand_file))][:a.n_cand]
else:
    D, full_, base_ = {}, {}, {}
    for line in open(a.stage2):
        r = json.loads(line)
        if "path" not in r: continue
        D[(r["video"], r["layer"], r["head"])] = r["d"]; full_[r["video"]] = r["d_full"]; base_[r["video"]] = r["base_margin"]
    hs = sorted({(l, h) for (_, l, h) in D}); vs = sorted(full_)
    assert len(vs) == 156 and all((v, *h) in D for v in vs for h in hs), "stage-2 file incomplete"
    sc = {h: float(np.mean([(D[(v, *h)] - full_[v]) * np.sign(base_[v]) for v in vs])) for h in hs}
    cand = sorted(hs, key=lambda h: -sc[h])[:a.n_cand]
vids = split["tasks"][task][a.part][a.skip_n:a.skip_n + a.n_videos]
rec_in, full, base = {}, {}, {}
if os.path.exists(a.out):
    for line in open(a.out):
        try: r = json.loads(line)
        except ValueError: continue
        if "step" in r: rec_in[(r["step"], r["video"], tuple(r["cand"]))] = r["d"]
        elif "full" in r: full[r["video"]] = r["full"]; base[r["video"]] = r["base_margin"]
fo = open(a.out, "a"); 
if os.path.getsize(a.out) == 0 or not a.resume: fo.write(json.dumps({"meta": {"script": "flow_greedy.py", "path": PATH, "task": task, "n_cand": len(cand), "cand": [list(c) for c in cand], "n_videos": len(vids), "skip_n": a.skip_n, "steps": a.steps, "split_sha256": hashlib.sha256(open(a.split, "rb").read()).hexdigest(), "readout": "fp32_lm_head" if a.fp32_readout else "bf16", "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}}) + "\n"); fo.flush()
S, t0 = [], time.time()
for step in range(1, a.steps + 1):
    remaining = [c for c in cand if c not in S]
    for vid in vids:
        todo = [c for c in remaining if (step, vid, c) not in rec_in]
        if not todo and vid in full: continue
        c0 = prepare(task, vid)
        if c0 is None: continue
        blk = c0["block"][PATH]; n = blk.shape[-1]
        if vid not in full:
            mf = margin_with(c0, {l: blk for l in RANGES[PATH]}); full[vid] = mf - c0["mb"]; base[vid] = c0["mb"]
            fo.write(json.dumps({"video": vid, "full": full[vid], "base_margin": c0["mb"]}) + "\n"); fo.flush()
        for cd in todo:
            restore = S + [cd]; masks = {x: blk for x in RANGES[PATH]}
            for l in sorted({l for l, _ in restore}):
                one = blk.expand(1, H, n, n).clone()
                for (ll, hh) in restore:
                    if ll == l: one[:, hh] = c0["causal"][:, 0]
                masks[l] = one
            d = margin_with(c0, masks) - c0["mb"]; rec_in[(step, vid, cd)] = d
            fo.write(json.dumps({"step": step, "video": vid, "cand": list(cd), "d": d}) + "\n"); fo.flush(); del masks
        del c0; torch.cuda.empty_cache()
    score = {cd: float(np.mean([(rec_in[(step, v, cd)] - full[v]) * np.sign(base[v]) for v in vids if v in full])) for cd in remaining}
    best = max(remaining, key=lambda cd: score[cd]); S.append(best)
    fo.write(json.dumps({"chosen": {"step": step, "head": list(best), "score": score[best], "n_videos": len(vids)}}) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] step {step}: add {best} score {score[best]:+.3f} set {S}", flush=True)
fo.close(); print("done", S)
