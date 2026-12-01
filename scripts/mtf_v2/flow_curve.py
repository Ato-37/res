"""Restore-top-k curve for one pathway: R(k) for the k best heads of the single-restore ranking, vs layer-count matched random sets.
Same loss/R as flow_minimal.py; --out may start as a copy of the minimal-search file to reuse its cached margins."""    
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
ap.add_argument("--task", default="Action Antonym"); ap.add_argument("--path", choices=["q2l", "v2q"], required=True); ap.add_argument("--select", required=True)
ap.add_argument("--n_search", type=int, default=40); ap.add_argument("--n_screen", type=int, default=20); ap.add_argument("--n_val", type=int, default=78); ap.add_argument("--tol", type=float, default=0.05)
ap.add_argument("--n_add", type=int, default=5); ap.add_argument("--loo", required=True); ap.add_argument("--ks", default="10,20,40,80,160"); ap.add_argument("--n_random", type=int, default=2); ap.add_argument("--max_screen", type=int, default=0, help="smoke only")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT"))); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fp32_readout", action="store_true")
a = ap.parse_args()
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

import functools, random, re, time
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

import numpy as np
from scipy import stats
(_k, info), = json.load(open(a.select)).items(); assert _k.split(":")[0] == a.path
TOP = [tuple(h) for h in info["top"]]; PATH = a.path
universe = [(l, h) for l in RANGES[PATH] for h in range(H)]
dev = split["tasks"][a.task]["dev"]
SEARCH = dev[30:30 + a.n_search]; VAL = dev[108:108 + a.n_val]; SCREEN = SEARCH[:a.n_screen]
assert not set(SEARCH) & set(VAL)

meta = {"script": "flow_curve.py", "path": PATH, "task": a.task, "top": TOP, "n_search": len(SEARCH), "n_screen": len(SCREEN), "n_val": len(VAL), "tol": a.tol, "n_add": a.n_add,
        "split_sha256": hashlib.sha256(open(a.split, "rb").read()).hexdigest(), "host": __import__("socket").gethostname(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "readout": "fp32_lm_head" if a.fp32_readout else "bf16"}
CACHE = {}
if os.path.exists(a.out):
    for line in open(a.out):
        try: r = json.loads(line)
        except ValueError: continue
        if "key" in r: CACHE[(r["key"], r["video"], r["variant"])] = r["margin"]
fo = open(a.out, "a")
fo.write(json.dumps({"meta": meta, "cached": len(CACHE)}) + "\n"); fo.flush()

PREP = {}
def to(c, dev_):
    c["inputs"] = {k: (v.to(dev_) if torch.is_tensor(v) else v) for k, v in c["inputs"].items()}
    c["block"] = {k: v.to(dev_) for k, v in c["block"].items()}; c["causal"] = c["causal"].to(dev_)
def prepared(vid, var):
    k = (vid, var)
    if k not in PREP:
        c = prepare(a.task, vid, VARIANTS[var]); assert c is not None, vid
        c["block"] = {PATH: c["block"][PATH]}; c["inputs"] = dict(c["inputs"]); c.pop("ex", None); to(c, "cpu"); PREP[k] = c
    c = dict(PREP[k]); to(c, model.device); return c

@torch.no_grad()
def margin_blocked(c, blocked):
    by = defaultdict(list); saved = {}
    for l, h in blocked: by[l].append(h)
    def wrap(fn, l):
        @functools.wraps(fn)
        def w(*args, **kw):
            if kw["position_ids"].size(-1) == kw["attention_mask"].size(-1):
                blk = c["block"][PATH]; n = blk.shape[-1]
                if len(by[l]) == H: kw["attention_mask"] = blk
                else:
                    m = c["causal"].expand(1, H, n, n).clone(); m[:, by[l]] = blk[:, 0:1]; kw["attention_mask"] = m
            return fn(*args, **kw)
        return w
    for l in by:
        saved[l] = target.layers[l].self_attn.forward; target.layers[l].self_attn.forward = wrap(saved[l], l)
    try: return margin_with(c, None)
    finally:
        for l, f in saved.items(): target.layers[l].self_attn.forward = f

def key_of(S):
    return "NONE" if S is None else "S:" + " ".join(f"{l}.{h}" for l, h in sorted(S))

def margins(S, vids):
    """margin per (video, variant) with only the heads in S restored (S None = no block at all). Cached."""
    key = key_of(S); out = []
    for vid in vids:
        for var in VARIANTS:
            k = (key, vid, var)
            if k not in CACHE:
                c = prepared(vid, var)
                m = c["mb"] if S is None else margin_blocked(c, [x for x in universe if x not in set(S)])
                CACHE[k] = m; fo.write(json.dumps({"key": key, "video": vid, "variant": var, "margin": m}) + "\n"); fo.flush()
                del c
            out.append(CACHE[k])
    return np.array(out)

def per_video(S, vids):  # |margin(S) - margin(none)| averaged over the 2 content orders
    return np.abs(margins(S, vids) - margins(None, vids)).reshape(len(vids), -1).mean(1)
def loss(S, vids): return float(per_video(S, vids).mean())
def changed(S, vids): return float(np.mean((margins(S, vids) > 0) != (margins(None, vids) > 0)))
def R(S, vids): return 1 - loss(S, vids) / loss([], vids)
def log(stage, **kw):
    print(f"[{time.time()-t0:.0f}s] {stage} " + json.dumps(kw), flush=True); fo.write(json.dumps({"stage": stage, **kw}) + "\n"); fo.flush()
def names(S): return [f"{l}.{h}" for l, h in S]

def backward(pool, stage, threshold):
    S = list(pool); path = [(list(S), R(S, SEARCH))]
    log(stage, size=len(S), set=names(S), R=path[-1][1], changed=changed(S, SEARCH))
    while len(S) > 1:
        cand = [(loss([x for x in S if x != h], SEARCH), h) for h in S]
        _, drop = min(cand); S = [x for x in S if x != drop]; path.append((list(S), R(S, SEARCH)))
        log(stage, size=len(S), dropped=names([drop])[0], set=names(S), R=path[-1][1], changed=changed(S, SEARCH))
    ok = [S_ for S_, r in path if r >= threshold]
    return min(ok, key=len) if ok else None

t0 = time.time()
D, full, base = defaultdict(dict), {}, {}
for line in open(a.loo):
    r = json.loads(line)
    if "path" not in r: continue
    D[(r["layer"], r["head"])][r["video"]] = r["d"]; full[r["video"]] = r["d_full"]; base[r["video"]] = r["base_margin"]
assert len(D) == len(universe), (len(D), len(universe))
score = {h: np.mean([(D[h][v] - full[v]) * np.sign(base[v]) for v in D[h]]) for h in D}
rank = sorted(universe, key=lambda h: -score[h]); assert rank[:10] == TOP, "ranking does not reproduce the top-10"
log("curve_base", full_loss=loss([], VAL), full_changed=changed([], VAL))
rr = random.Random(777)
for k in [int(x) for x in a.ks.split(",")]:
    S = rank[:k]; rs = []
    for i in range(a.n_random):
        T = []
        for l in sorted({l for l, _ in S}): T += rr.sample([(l, h) for h in range(H)], sum(1 for y in S if y[0] == l))
        rs.append([R(T, VAL), changed(T, VAL)])
    log("curve", k=k, R=R(S, VAL), changed=changed(S, VAL), random=rs)
fo.close(); print("done", time.time() - t0)
