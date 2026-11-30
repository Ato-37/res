"""Which part of the question does the last token need? Block, in all heads of the q2l layers, the last row from: the 1st listed option line,
the 2nd listed option line, both option lines, the rest of the question (stem), or the whole question. Two variants: content order orig/swapped."""   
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
ap.add_argument("--out", required=True); ap.add_argument("--split", required=True); ap.add_argument("--part", choices=["dev"], default="dev")
ap.add_argument("--n_per_task", type=int, default=0); ap.add_argument("--skip_n", type=int, default=30)
ap.add_argument("--task", required=True); ap.add_argument("--done_from", default="")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT"))); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fp32_readout", action="store_true")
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
@torch.no_grad()
def margin_with(c, masks):
    torch.cuda.empty_cache()  # keep the allocator under 16 GB (WSL spills to host memory otherwise)
    undo = install(target.layers, masks) if masks else (lambda: None)
    try: out = model(**c["inputs"], use_cache=False)  # no KV cache: avoids spilling past 16 GB
    finally: undo()
    lp = torch.log_softmax(out.logits[0, -1].float(), 0)[[vocab[l] for l in c["letters"]]]
    g = c["letters"].index(c["gt"])
    return (lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max()).item()

def prepare(task, vid, variant):
    qi = [i for i in idx_by[task] if dataset.data_list[i]["data"]["video"] == vid]
    if not qi: return None
    ex = dataset[qi[0]]
    ex = dict(ex); m = re.fullmatch(r"(.*Options:\n)\(A\) ([^\n]*)\n\(B\) ([^\n]*)(\n?)", ex["question"], re.S)
    assert m and len(ex["false_options"]) == 1, repr(ex["question"])
    stem, texts, tail = m.group(1), [m.group(2), m.group(3)], m.group(4)
    gold_content = "AB".index(ex["answer"][1])
    corder = [1, 0] if variant[0] == "s" else [0, 1]          # which original content is listed 1st, 2nd
    labels = ["B", "A"] if variant[1] == "s" else ["A", "B"]  # label of the 1st, 2nd listed option
    ex["question"] = stem + f"({labels[0]}) {texts[corder[0]]}\n({labels[1]}) {texts[corder[1]]}" + tail
    letters = ["A", "B"]; gt = labels[corder.index(gold_content)]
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

import functools, random, re
VARIANTS = {"oo": ("o", "o"), "so": ("s", "o")}  # (content order, label order)

@torch.no_grad()
def forward_logp(c, path=None, blocked=(), capture=()):
    by = defaultdict(list); store = {}; saved = {}
    for l, h in blocked: by[l].append(h)
    cap = defaultdict(list)
    for l, h in capture: cap[l].append(h)
    def wrap(fn, l):
        @functools.wraps(fn)
        def w(*args, **kw):
            if l in by and kw["position_ids"].size(-1) == kw["attention_mask"].size(-1):
                blk = c["block"][path]; n = blk.shape[-1]
                if len(by[l]) == H: kw["attention_mask"] = blk
                else:
                    m = c["causal"].expand(1, H, n, n).clone(); m[:, by[l]] = blk[:, 0:1]; kw["attention_mask"] = m
            if l in cap:
                kw["output_attentions"] = True
                out = fn(*args, **kw)
                for h in cap[l]: store[(l, h)] = out[1][0, h, c["last"]].float().cpu()
                return (out[0], None, out[2])
            return fn(*args, **kw)
        return w
    for l in set(by) | set(cap):
        saved[l] = target.layers[l].self_attn.forward; target.layers[l].self_attn.forward = wrap(saved[l], l)
    torch.cuda.empty_cache()
    try: out = model(**c["inputs"], use_cache=False)
    finally:
        for l, f in saved.items(): target.layers[l].self_attn.forward = f
    lp = torch.log_softmax(out.logits[0, -1].float(), 0)
    return [lp[vocab["A"]].item(), lp[vocab["B"]].item()], store

def option_positions(c):
    """LLM positions of the 1st and 2nd listed option line, '(X) text'."""
    tok = processor.tokenizer; enc = tok(c["prompt"], return_offsets_mapping=True)
    assert enc["input_ids"] == c["inputs"]["input_ids"][0].tolist()
    p = c["prompt"]; opt = p.index("Options:"); out = []; at = opt
    for _ in range(2):
        st = p.index("(", at); en = p.index("\n", st) if "\n" in p[st:] else len(p); at = en
        out.append([i if i < c["ph"] else i + c["nvis"] - 1 for i, (s_, e_) in enumerate(enc["offset_mapping"]) if i != c["ph"] and st <= e_ - 1 < en])
    assert out[0] and out[1], out
    return out

meta = {"script": "flow_span.py", "task": a.task, "skip_n": a.skip_n, "n_per_task": a.n_per_task, "layers": [RANGES["q2l"].start, RANGES["q2l"].stop - 1], "variants": VARIANTS,
        "split_sha256": hashlib.sha256(open(a.split, "rb").read()).hexdigest(), "host": __import__("socket").gethostname(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "readout": "fp32_lm_head" if a.fp32_readout else "bf16"}
done = set()
for f in [x for x in a.done_from.split(",") if x]:
    for line in open(f):
        try: r = json.loads(line)
        except ValueError: continue
        if "video" in r: done.add(r["video"])
fo = open(a.out, "w"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()
t0 = time.time()
vids = split["tasks"][a.task][a.part][a.skip_n:]
if a.n_per_task: vids = vids[:a.n_per_task]
for i, vid in enumerate(vids):
    if vid in done: continue
    rec = {"video": vid, "variants": {}}
    for name, var in VARIANTS.items():
        c = prepare(a.task, vid, var)
        if c is None: break
        pos = option_positions(c)
        q = c["question"]; last = c["last"]
        pos = [[x for x in P if x in set(q)] for P in pos]  # drop the trailing space token after the question
        assert pos[0] and pos[1] and not set(pos[0]) & set(pos[1])
        spans = {"opt1": pos[0], "opt2": pos[1], "both_opts": pos[0] + pos[1], "stem": [x for x in q if x not in set(pos[0] + pos[1])], "question": q}
        v = {"gold": c["gt"], "corder": [1, 0] if var[0] == "s" else [0, 1], "labels": ["A", "B"], "none": forward_logp(c)[0], "n_tokens": {k: len(x) for k, x in spans.items()}}
        ntoks = c["block"]["q2l"].shape[-1]
        for k, keys in spans.items():
            c["block"][k] = precompute_attention_masks(ntoks, 1, [[last]], [keys], model.dtype, model.device)
            v[k] = forward_logp(c, k, [(l, h) for l in RANGES["q2l"] for h in range(H)])[0]
        rec["variants"][name] = v
        if i == 0: print("VARIANT", name, repr(c["ex"]["question"]), "gold", c["gt"], flush=True)
    if len(rec["variants"]) != len(VARIANTS): print("MISSING", vid, flush=True); continue
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    if i % 10 == 0: print(f"[{time.time()-t0:.0f}s] {a.task} {i+1}/{len(vids)}", flush=True)
fo.close(); print("done", time.time() - t0)
