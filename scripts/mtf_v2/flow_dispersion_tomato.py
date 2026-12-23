"""OPTION-DISPERSION diagnostic (experiments/2026-12-23_option_dispersion_plan.md): per question (order 0 only) norm/alignment of Delta on the G30 heads and the first-order vs actual margin shift. Derived from flow_heads_tomato.py + flow_gradsearch.py. Original: Stage 3 adapter (TOMATO, eval only; copy of flow_heads.py eval path). Options 3-7 (letters A-G); n cyclic shifts of option order.
Cohort file: JSON list of [task_type, ordinal within task] (ordinal = position in that task json; unique even when a video key repeats). --only restricts the injected sets (base is always run). Original docstring: Stage 2: head-restricted injection of the order-dependent part of attention output. Protocol: experiments/2026-12-17_stage2_heads_protocol.md.
z_l = input of o_proj at the last position (32 heads x 128). For a head set S: z_l[h] += beta * (z_fwd_l[h] - z_rev_l[h]) for (l,h) in S, applied in the
normal forward pass; z_fwd/z_rev come from clean forward passes with the original / frame-reversed input (8 frames).
Modes: profile (label-free: per-head ||dc||/||h|| over 50 dev videos -> frozen head sets JSON) | eval (all option orders; base + each head set).
Usage: flow_heads.py --mode profile --out SETS.json
       flow_heads.py --mode eval --part dev|test --sets SETS.json --beta 1.0 --out RUN.jsonl [--n N] [--resume]"""
import sys, os, json, argparse, time, hashlib, subprocess, random
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pathway_reg_orders import eval_orders

ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["eval"], default="eval"); ap.add_argument("--out", required=True)
ap.add_argument("--cohort", required=True); ap.add_argument("--only", default="C"); ap.add_argument("--ctrl_meta", default=""); ap.add_argument("--ctrl_set", default=""); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--sets", default=""); ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--resume", action="store_true")
ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out}")


import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset

pooling = (8, 12, 12)
model, processor, ds = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tomato", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=pooling, force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
layers = model.language_model.model.layers; L = len(layers); vocab = processor.tokenizer.get_vocab()
NH, HD = 32, 128; assert layers[0].self_attn.o_proj.in_features == NH * HD
IDX = {}; _cnt = {}
for i in range(len(ds.data_list)):  # (task_type, ordinal within task): robust to duplicated video keys (several questions per video)
    t_ = ds.data_list[i]["task_type"]; IDX[(t_, _cnt.get(t_, 0))] = i; _cnt[t_] = _cnt.get(t_, 0) + 1

def examples(task, vid, orders_wanted=None):
    i = IDX[(task, vid)]; data = ds.data_list[i]["data"]; orig = data["options"]; ans = data["answer"]; frames = None
    orders = eval_orders(len(orig))
    for k, order in enumerate(orders if orders_wanted is None else orders[:orders_wanted]):
        data["options"] = [orig[j] for j in order]; data["answer"] = order.index(ans)
        try: ex = ds[i]
        finally: data["options"] = orig; data["answer"] = ans
        if frames is None: frames = ex["video_pils"]
        yield k, ex, frames, len(orig)

def inputs_for(ex, frames):
    conv = conv_templates["eval_mvbench"].copy(); conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    x = processor(text=conv.get_prompt(), images=frames, return_tensors="pt").to(model.device); x["media_type"] = "video"
    return x

@torch.no_grad()
def forward(x, capture=False, inject=None):
    """Return (last-position logits, capture dict). capture: z[l] = o_proj input and hres[l] = layer output at the last position (float).
    inject: {layer: float tensor [4096]} added to o_proj input at the last position."""
    torch.cuda.empty_cache(); cap = {"z": {}, "h": {}}; hooks = []
    for l in range(L):
        def pre(mod, args, l=l):
            z = args[0]
            if capture: cap["z"][l] = z[0, -1].float().clone()
            if inject is not None and l in inject:
                z = z.clone(); z[0, -1] = z[0, -1] + inject[l].to(z.dtype)
                return (z,) + tuple(args[1:])
        def post(mod, args, out, l=l):
            if capture: cap["h"][l] = (out[0] if isinstance(out, tuple) else out)[0, -1].float().clone()
        hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre)); hooks.append(layers[l].register_forward_hook(post))
    try: out = model(**x, use_cache=False)
    finally:
        for h in hooks: h.remove()
    return out.logits[0, -1].float(), cap


meta = {"script": "flow_dispersion_tomato.py", "script_sha256": sha(os.path.abspath(__file__)), "cohort_sha256": sha(a.cohort), "sets_sha256": sha(a.sets), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")),
        "readout": "fp32_lm_head", "num_frames": 8, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "beta": a.beta, "set": "G30"}
drop = lambda: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)
S = json.load(open(a.sets))["sets"]["G30"]; cohort = [tuple(x) for x in json.load(open(a.cohort))]; cohort = cohort[:a.n] if a.n else cohort
m30 = torch.zeros(L, NH, device=model.device)
for l, h in S: m30[l, h] = 1
meta["cohort"] = [list(x) for x in cohort]
fo = open(a.out, "x"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

def run_full(x):
    torch.cuda.empty_cache(); cap = {"z": {}}; hooks = []
    for l in range(L):
        def pre(mod, args, l=l): cap["z"][l] = args[0][0, -1].float().clone()
        hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    try:
        with torch.no_grad(): out = model(**x, use_cache=True)
    finally:
        for h in hooks: h.remove()
    pkv = out.past_key_values
    if hasattr(pkv, "to_legacy_cache"): pkv = pkv.to_legacy_cache()
    crop = tuple((k[:, :, :-1], v[:, :, :-1]) for k, v in pkv)
    return out.logits[0, -1].float(), cap, crop, x["input_ids"][0, -1]

def run_last(crop, last_id, inject=None, eps=None):
    hooks = []
    for l in range(L):
        if (inject is not None and l in inject) or (eps is not None and l in eps):
            def pre(mod, args, l=l):
                z = args[0].clone(); add = 0
                if inject is not None and l in inject: add = add + inject[l]
                if eps is not None and l in eps: add = add + eps[l]
                z[0, -1] = z[0, -1] + add.to(z.dtype); return (z,) + tuple(args[1:])
            hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    try: out = model.language_model(input_ids=last_id.view(1, 1), past_key_values=crop, use_cache=True)
    finally:
        for h in hooks: h.remove()
    return out.logits[0, -1].float()

def margin(logits, ids, g):
    lp = torch.log_softmax(logits, 0)[ids]; return lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max()

t0 = time.time()
for i, (task, vid) in enumerate(cohort):
    if i % 3 == 0: drop()
    rec = {"task": task, "video": vid}
    for k, ex, frames, nopt in examples(task, vid, orders_wanted=1):
        letters = list("ABCDEFG"[:nopt]); gt = ex["answer"][1]; ids = [vocab[c] for c in letters]; g = letters.index(gt)
        x = inputs_for(ex, frames); lrev, cr = forward(inputs_for(ex, frames[::-1]), capture=True); m_rev = float(margin(lrev, ids, g))
        lf, cf, crop, last_id = run_full(x)
        delta = {l: cf["z"][l] - cr["z"][l] for l in range(L)}
        with torch.no_grad(): lb = run_last(crop, last_id); base = float(margin(lb, ids, g))
        eps = {l: torch.zeros(NH * HD, device=model.device, dtype=torch.float32, requires_grad=True) for l in range(L)}
        with torch.enable_grad():
            mm = margin(run_last(crop, last_id, eps=eps), ids, g); grads = torch.autograd.grad(mm, [eps[l] for l in range(L)])
        dn2 = zn2 = gn2 = sc = 0.0; dall = zall = 0.0
        for l in range(L):
            msk = m30[l].repeat_interleave(HD); d = delta[l]; z = cf["z"][l]; gr = grads[l]
            dn2 += float(((d * msk) ** 2).sum()); zn2 += float(((z * msk) ** 2).sum()); gn2 += float(((gr * msk) ** 2).sum()); sc += float((gr * d * msk).sum())
            dall += float((d ** 2).sum()); zall += float((z ** 2).sum())
        with torch.no_grad(): act = float(margin(run_last(crop, last_id, inject={l: a.beta * m30[l].repeat_interleave(HD) * delta[l] for l in range(L) if m30[l].any()}), ids, g)) - base
        rec.update({"n_options": nopt, "gold": g, "m_base": base, "m_rev": m_rev, "m_full_minus_cache": float(margin(lf, ids, g)) - base, "dnorm": dn2 ** .5, "znorm": zn2 ** .5, "gnorm": gn2 ** .5, "first_order": sc,
                    "cos": sc / ((dn2 ** .5) * (gn2 ** .5) + 1e-12), "actual_shift": act, "dnorm_all": dall ** .5, "znorm_all": zall ** .5})
    fo.write(json.dumps(rec) + "\n"); fo.flush(); print(f"[{time.time()-t0:.0f}s] {i+1}/{len(cohort)} {task} n={nopt} done", flush=True)
fo.close(); print("done", time.time() - t0)
