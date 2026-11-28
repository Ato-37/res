"""Range knockout (paper layer ranges) with row-matched nulls, one row per video. Conditions: v2q, q2l, ff, q2l_null (last row blocks the same
number of random earlier non-question keys), ff_null (each vision row blocks the same number of random earlier vision keys), posctl (all
post-video rows x video keys, all layers). Record d = margin(condition) - margin(no block)."""
import sys, os, json, argparse, time, hashlib
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
import torch
from collections import defaultdict
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range, find_inter_frame_block_ranges
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_mask import install
from flow_v2_null import rowmatched_null_mask

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--split", required=True); ap.add_argument("--part", choices=["dev"], default="dev")
ap.add_argument("--tasks", default="Action Antonym,Scene Transition"); ap.add_argument("--n_per_task", type=int, default=0, help="0 = all after skip"); ap.add_argument("--skip_n", type=int, default=30)
ap.add_argument("--done_from", default=""); ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT"))); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fp32_readout", action="store_true")
a = ap.parse_args()
if os.path.exists(a.out): raise SystemExit(f"exists {a.out}")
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
L = {"v2q": RANGES["v2q"], "q2l": RANGES["q2l"], "q2l_null": RANGES["q2l"], "ff": RANGES["ff"], "ff_null": RANGES["ff"], "posctl": range(num_layers)}
meta = {"script": "flow_range.py", "split_sha256": hashlib.sha256(open(a.split, "rb").read()).hexdigest(), "layers": {k: [v.start, v.stop - 1] for k, v in L.items()}, "tasks": a.tasks, "skip_n": a.skip_n, "n_per_task": a.n_per_task, "seed": a.seed,
        "host": __import__("socket").gethostname(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "readout": "fp32_lm_head" if a.fp32_readout else "bf16"}
done = set()
for f in [x for x in a.done_from.split(",") if x]:
    for line in open(f):
        try: r = json.loads(line)
        except ValueError: continue
        if "video" in r: done.add((r["task"], r["video"]))
fo = open(a.out, "w"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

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
    g = torch.Generator(device="cpu"); g.manual_seed(int(hashlib.sha256(f"{a.seed}:{task}:{vid}".encode()).hexdigest()[:12], 16))
    pool = [k for k in range(last) if k < question[0] or k > question[-1]]
    pick = [pool[i] for i in torch.randperm(len(pool), generator=g)[:len(question)].tolist()]
    c["block"]["q2l_null"] = precompute_attention_masks(ntoks, 1, [[last]], [pick], model.dtype, model.device)
    gg = torch.Generator(device=model.device); gg.manual_seed(g.initial_seed())
    c["block"]["ff_null"], n_null = rowmatched_null_mask(ntoks, 1, ph, nvis, 8, model.dtype, model.device, gen=gg)
    low = torch.tril(torch.ones(ntoks, ntoks, dtype=torch.bool, device=model.device))
    count = lambda k: int(((c["block"][k][0, 0] < -1e4) & low).sum()) - 0
    base_cells = int(((c["causal"][0, 0] < -1e4) & low).sum())
    assert count("ff") - base_cells == n_null and count("ff_null") - base_cells == n_null, (count("ff"), count("ff_null"), n_null)
    assert count("q2l") == count("q2l_null"), (count("q2l"), count("q2l_null"))
    c["block"]["posctl"] = precompute_attention_masks(ntoks, 1, [list(range(ph + nvis, ntoks))], [vision], model.dtype, model.device)
    c["n_cells"] = {"ff": n_null, "q2l": len(question)}
    c["mb"] = margin_with(c, None)
    return c

t0 = time.time()
for task in a.tasks.split(","):
    vids = split["tasks"][task][a.part][a.skip_n:]
    if a.n_per_task: vids = vids[:a.n_per_task]
    for i, vid in enumerate(vids):
        if (task, vid) in done: continue
        c = prepare(task, vid)
        if c is None: print("MISSING", task, vid, flush=True); continue
        d = {k: margin_with(c, {l: c["block"][k] for l in L[k]}) - c["mb"] for k in L}
        fo.write(json.dumps({"task": task, "video": vid, "base_margin": c["mb"], "d": d, "n_cells": c["n_cells"]}) + "\n"); fo.flush()
        if i % 20 == 0: print(f"[{time.time()-t0:.0f}s] {task} {i+1}/{len(vids)}", flush=True)
fo.close(); print("done", time.time() - t0)
