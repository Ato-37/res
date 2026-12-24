"""HEAD-CONTRIBUTION variant (experiments/2026-12-24_g30_head_contribution_plan.md): per-head single-add / leave-one-out / random-head single-add on the TOMATO pairwise cohort via last-token recomputation from a KV cache. Derived from PAIRWISE variant (experiments/2026-12-23_tomato_pairwise_plan.md): each question reduced to gold vs ONE random distractor (seed per (task, ordinal)), both orders, letters A/B. Derived from flow_heads_tomato.py. Original: Stage 3 adapter (TOMATO, eval only; copy of flow_heads.py eval path). Options 3-7 (letters A-G); n cyclic shifts of option order.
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
ap.add_argument("--sets", default=""); ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--resume", action="store_true"); ap.add_argument("--pair_seed", type=int, default=20261223)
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

PICK = {}
def examples(task, vid, orders_wanted=None):
    i = IDX[(task, vid)]; data = ds.data_list[i]["data"]; orig = data["options"]; ans = data["answer"]; frames = None
    gold = orig[ans]; wrong = [j for j in range(len(orig)) if j != ans]
    seed = int(hashlib.sha256(f"{a.pair_seed}|{task}|{vid}".encode()).hexdigest()[:12], 16); dj = wrong[random.Random(seed).randrange(len(wrong))]
    pair = [gold, orig[dj]]; PICK[(task, vid)] = dj; orders = [[0, 1], [1, 0]]
    for k, order in enumerate(orders if orders_wanted is None else orders[:orders_wanted]):
        data["options"] = [pair[j] for j in order]; data["answer"] = order.index(0)
        try: ex = ds[i]
        finally: data["options"] = orig; data["answer"] = ans
        if frames is None: frames = ex["video_pils"]
        yield k, ex, frames, 2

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

meta = {"script": "flow_heads_tomato_pairwise.py", "mode": a.mode, "script_sha256": sha(os.path.abspath(__file__)), "cohort_sha256": sha(a.cohort), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")),
        "readout": "fp32_lm_head", "num_frames": 8, "num_layers": L, "torch": torch.__version__, "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(0)}
drop = lambda: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)

S = json.load(open(a.sets))["sets"]; names = a.only.split(","); S = {k: S[k] for k in names}
cohort = [tuple(x) for x in json.load(open(a.cohort))]; cohort = cohort[:a.n] if a.n else cohort
meta.update({"pair_seed": a.pair_seed, "ctrl_meta": a.ctrl_meta, "ctrl_set": a.ctrl_set, "beta": a.beta, "sets_sha256": sha(a.sets), "sets": names, "cohort": [list(x) for x in cohort]})
ctrl_flag = {}
if a.ctrl_meta:
    for m_ in json.load(open(a.ctrl_meta)): ctrl_flag[(m_["task"], m_["ordinal"])] = m_["null_control"]
masks = {}
for k, hs in S.items():
    m = {}
    for l, h in hs:
        m.setdefault(l, torch.zeros(NH, HD)); m[l][h] = 1
    masks[k] = {l: v.reshape(-1).to(model.device) for l, v in m.items()}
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


# ---- last-token recomputation: injection only touches the last position, so the prefix KV cache is unaffected ----
lm = model.language_model; EMB = {}
lm.register_forward_pre_hook(lambda m, args, kwargs: EMB.__setitem__("e", kwargs["inputs_embeds"].detach()) if kwargs.get("inputs_embeds") is not None else None, with_kwargs=True)
@torch.no_grad()
def cont(prefix, last_emb, inject=None):
    hooks = []
    if inject:
        for l, v in inject.items():
            def pre(mod, args, v=v):
                z = args[0].clone(); z[0, -1] = z[0, -1] + v.to(z.dtype); return (z,) + tuple(args[1:])
            hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    try: out = lm(inputs_embeds=last_emb, past_key_values=prefix, use_cache=True)
    finally:
        for h in hooks: h.remove()
    return out.logits[0, -1].float()
G = S["G30"]; Gset = [tuple(x) for x in G]
rg = random.Random(20261224); allh = [(l, h) for l in range(L) for h in range(NH) if (l, h) not in set(Gset)]; RAND = rg.sample(allh, 30)
meta["random_heads"] = [list(x) for x in RAND]
def vec(heads, delta):
    m = {}
    for l, h in heads:
        m.setdefault(l, torch.zeros(NH * HD, device=model.device)); m[l][h * HD:(h + 1) * HD] = a.beta * delta[l][h * HD:(h + 1) * HD]
    return m
t0 = time.time()
for i, (task, vid) in enumerate(cohort):
    if i % 3 == 0: drop()
    if (task, vid) in done: continue
    rec = {"task": task, "video": vid, "orders": []}
    for k, ex, frames, nopt in examples(task, vid):
        letters = list("ABCDEFG"[:nopt]); gt = ex["answer"][1]; ids = [vocab[x] for x in letters]; g = letters.index(gt)
        x = inputs_for(ex, frames); _, cr = forward(inputs_for(ex, frames[::-1]), capture=True); base_logits, cf = forward(x, capture=True)
        emb = EMB["e"]; delta = {l: cf["z"][l] - cr["z"][l] for l in range(L)}
        with torch.no_grad(): prefix = lm(inputs_embeds=emb[:, :-1], use_cache=True).past_key_values
        last = emb[:, -1:]
        def read(logits):
            lp = torch.log_softmax(logits, 0)[ids]
            return {"pred": int(lp.argmax()), "m": float(lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max())}
        row = {"order": k, "gold": g, "n_options": len(letters), "base_full": read(base_logits), "base": read(cont(prefix, last)), "G30": read(cont(prefix, last, vec(Gset, delta)))}
        row["parity_maxabs"] = float((cont(prefix, last) - base_logits).abs().max())
        row["single"] = [read(cont(prefix, last, vec([hh], delta))) for hh in Gset]
        row["loo"] = [read(cont(prefix, last, vec([x_ for x_ in Gset if x_ != hh], delta))) for hh in Gset]
        row["rand"] = [read(cont(prefix, last, vec([hh], delta))) for hh in RAND]
        if i == 0 and k == 0: print("parity max|logit diff| cont vs full:", row["parity_maxabs"], "G30 cont vs full-forward:", float((cont(prefix, last, vec(Gset, delta)) - forward(x, inject=vec(Gset, delta))[0]).abs().max()), flush=True)
        rec["orders"].append(row)
    rec["distractor_idx"] = PICK[(task, vid)]; fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {i+1}/{len(cohort)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
