"""Fixed-test restoration of attention-high control heads, next to the frozen top 10 (same masking and margin as
flow_heldout_head_char.py). Per video: baseline, full block, restore_top10, restore_attn, block_attn.
Control sets come from results/mtf_attention_control_sets_20261205.json. Plan: experiments/2026-12-05_attention_control_plan.md
"""
import sys, os, json, argparse, time, hashlib
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
import torch
import subprocess
from collections import defaultdict
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range, find_inter_frame_block_ranges
sys.path.insert(0, os.path.expanduser("~/res_mtf_local/scripts/mtf_v2"))
from head_mask import install
from attention_control_io import load_done_from, write_run_header, abort_missing_video

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--split", required=True); ap.add_argument("--part", choices=["dev", "test"], default="dev")
ap.add_argument("--n_per_task", type=int, default=0); ap.add_argument("--skip_n", type=int, default=30)
ap.add_argument("--mode", choices=["knock", "attn"], required=True); ap.add_argument("--select", required=True); ap.add_argument("--task", required=True)
ap.add_argument("--control", required=True); ap.add_argument("--n_random", type=int, default=10); ap.add_argument("--rand_seed", type=int, default=777); ap.add_argument("--done_from", default="")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT"))); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fp32_readout", action="store_true")
a = ap.parse_args()
a.model_path = os.path.expanduser(a.model_path)
if os.path.exists(a.out): raise SystemExit(f"exists {a.out}")
# Fail closed before loading model/video data: freeze the published set and selection artifacts.
PINNED_CONTROL_SHA256 = "426f1ad1b3958b3def9691481e10a6af7cd3c619204330ea2e89eb9dc7cedb71"
PINNED_SPLIT_SHA256 = "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
PINNED_SELECTION_SHA256 = {
    "q2l": "807be063b8fe26f387079d8e8e5b10cbe9609debf14d0383459673484b00f2c3",
    "v2q": "189dfaab59931e53a5341a149cb5a776e55c74f74ba669c4ffc8bd30022ec722",
}
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
split_sha256 = sha256_file(a.split)
if split_sha256 != PINNED_SPLIT_SHA256:
    raise SystemExit("frozen split SHA-256 mismatch; refusing model load")
control_sha256 = sha256_file(a.control)
if control_sha256 != PINNED_CONTROL_SHA256:
    raise SystemExit("frozen control SHA-256 mismatch; refusing model load")
select_sha256 = sha256_file(a.select)
key, info = next(iter(json.load(open(a.select)).items()))
path = key.split(":")[0]
if path not in PINNED_SELECTION_SHA256 or select_sha256 != PINNED_SELECTION_SHA256[path]:
    raise SystemExit("frozen selection SHA-256 mismatch; refusing model load")
control_blob = json.load(open(a.control))
if key not in ("q2l:Action Antonym", "v2q:Action Antonym") or path not in control_blob:
    raise SystemExit("frozen selection/control key mismatch; refusing model load")
if [tuple(h) for h in control_blob[path]["top"]] != [tuple(h) for h in info["top"]]:
    raise SystemExit("frozen control top set differs from selection; refusing model load")
model_config_path = os.path.join(a.model_path, "config.json")
if not os.path.isfile(model_config_path):
    raise SystemExit("model config.json unavailable; refusing model load")
model_config_sha256 = sha256_file(model_config_path)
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
    c.update(prompt=conv.get_prompt(), ph=ph, nvis=nvis, question=question, last=last, ex=ex)
    c["mb"] = margin_with(c, None)
    return c

import functools, random
(key, info), = json.load(open(a.select)).items()
path = key.split(":")[0]; top = [tuple(h) for h in info["top"]]; task = a.task
if task not in ("Action Antonym", "Scene Transition") or key != f"{path}:Action Antonym":
    raise SystemExit("task/pair mismatch; refusing to run")
rr = random.Random(a.rand_seed); count = defaultdict(int)
for l, h in top: count[l] += 1
lm = [[(l, h) for l, c_ in sorted(count.items()) for h in rr.sample([h for h in range(H) if (l, h) not in top], c_)] for _ in range(a.n_random)]
universe = [(l, h) for l in RANGES[path] for h in range(H)]
def restore(S): return [x for x in universe if x not in set(S)]
control_info = control_blob[path]
control = [tuple(h) for h in control_info["control"]]
assert [tuple(h) for h in control_info["top"]] == top and not set(control) & set(top)
assert sorted(l for l, _ in control) == sorted(l for l, _ in top)
conds = [("full", universe), ("restore_top10", restore(top)), ("restore_attn", restore(control)), ("block_attn", control)]
meta = {"script": "flow_attention_control.py", "part": a.part, "control": control, "control_sha256": control_sha256, "selection_sha256": select_sha256,
        "model_config_sha256": model_config_sha256, "model_id": "LLaVA-NeXT-7B-Video-FT",
        "seed": a.seed, "rand_seed": a.rand_seed, "n_random": a.n_random,
        "num_frames": 8, "pooling_shape": list(pooling), "force_eager": True,
        "fp32_readout": bool(a.fp32_readout), "mode": a.mode, "pair": key, "task": task, "skip_n": a.skip_n, "n_per_task": a.n_per_task, "top": top, "lm_sets": lm, "rand_seed": a.rand_seed,
        "split_sha256": split_sha256, "host": __import__("socket").gethostname(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "readout": "fp32_lm_head" if a.fp32_readout else "bf16"}
vids = split["tasks"][task][a.part][a.skip_n:]
if a.n_per_task: vids = vids[:a.n_per_task]
try:
    done = load_done_from([x for x in a.done_from.split(",") if x], meta, vids)
except ValueError as e:
    raise SystemExit(str(e)) from e
# Exclusive creation prevents a concurrent or stale run from being overwritten.
write_run_header(a.out, meta)
fo = open(a.out, "a", encoding="utf-8")

@torch.no_grad()
def margin_blocked(c, blocked):
    """block `path` exactly in the (layer, head) list `blocked`."""
    blk = c["block"][path]; n = blk.shape[-1]; by = defaultdict(list)
    for l, h in blocked: by[l].append(h)
    def wrap(fn, l):
        @functools.wraps(fn)
        def w(*args, **kw):
            if kw["position_ids"].size(-1) == kw["attention_mask"].size(-1):
                if len(by[l]) == H: kw["attention_mask"] = blk
                else:
                    m = c["causal"].expand(1, H, n, n).clone(); m[:, by[l]] = blk[:, 0:1]; kw["attention_mask"] = m
            return fn(*args, **kw)
        return w
    saved = {}
    for l in list(by):
        saved[l] = target.layers[l].self_attn.forward; target.layers[l].self_attn.forward = wrap(saved[l], l)
    try: return margin_with(c, None)
    finally:
        for l, f in saved.items(): target.layers[l].self_attn.forward = f

def segments(c):
    """LLM position -> segment name, from character offsets in the prompt."""
    tok = processor.tokenizer; enc = tok(c["prompt"], return_offsets_mapping=True)
    ids = c["inputs"]["input_ids"][0].tolist(); assert enc["input_ids"] == ids, "tokenizer mismatch"
    p = c["prompt"]; q = c["ex"]["question"]; q0 = p.index(q.strip()[:20]); opt = p.index("Options:", q0)
    spans = []
    for i, L in enumerate(c["letters"]):
        s = p.index(f"({L})", opt); e = p.index("\n", s); spans += [(s, s + 3, f"letter{i}"), (s + 3, e, f"option{i}")]
    spans += [(q0, opt, "stem")]
    last_opt = max(e for _, e, n in spans)
    seg = {}
    for idx, (s, e) in enumerate(enc["offset_mapping"]):
        if idx == c["ph"]: continue
        pos = idx if idx < c["ph"] else idx + c["nvis"] - 1
        mid = e - 1
        name = next((n for a_, b_, n in spans if a_ <= mid < b_), None)
        if name is None: name = "pre" if idx < c["ph"] else ("after" if mid >= last_opt else "other_q")
        seg[pos] = name
    for k in range(c["nvis"]): seg[c["ph"] + k] = f"frame{k // 144}"
    return [seg[i] for i in range(c["last"] + 1)]

@torch.no_grad()
def attn_summary(c):
    layers = sorted(count); store = {}
    rows = [c["last"]] if path == "q2l" else c["question"]
    def wrap(fn, l):
        @functools.wraps(fn)
        def w(*args, **kw):
            kw["output_attentions"] = True
            out = fn(*args, **kw); store[l] = out[1][0][:, rows].float().mean(1).cpu()  # [H, keys], averaged over the path's query rows
            return (out[0], None, out[2])
        return w
    saved = {}
    for l in layers:
        saved[l] = target.layers[l].self_attn.forward; target.layers[l].self_attn.forward = wrap(saved[l], l)
    try: m = margin_with(c, None)
    finally:
        for l, f in saved.items(): target.layers[l].self_attn.forward = f
    assert abs(m - c["mb"]) < 0.05, (m, c["mb"])
    seg = segments(c); names = sorted(set(seg))
    idx = {n: torch.tensor([i for i, s in enumerate(seg) if s == n]) for n in names}
    return {"n_tokens": {n: len(v) for n, v in idx.items()}, "heads": {f"{l},{h}": {n: round(float(store[l][h, v].sum()), 5) for n, v in idx.items()} for l in layers for h in range(H)}}

t0 = time.time()
for i, vid in enumerate(vids):
    if i % 2 == 0: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True)
    if vid in done: continue
    c = prepare(task, vid)
    if c is None:
        fo.flush(); fo.close()
        abort_missing_video(vid)
    rec = {"video": vid, "base_margin": c["mb"], "gold_index": c["letters"].index(c["gt"]), "n_options": len(c["letters"])}
    assert a.mode == "knock"
    if a.mode == "knock": rec["d"] = {n: margin_blocked(c, b) - c["mb"] for n, b in conds}
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    if i % 10 == 0: print(f"[{time.time()-t0:.0f}s] {path} {task} {i+1}/{len(vids)}", flush=True)
fo.close(); print("done", time.time() - t0)
