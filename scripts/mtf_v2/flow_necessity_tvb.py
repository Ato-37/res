"""HEAD-NECESSITY (injection-side ablation) on the TVBench 613 cohort. Plan: experiments/2026-12-25_head_necessity_plan.md.
Per option order: z_fwd/z_rev from clean passes (original / frame-reversed), prefix KV cache once, then 1-token continuations injecting beta*(z_fwd-z_rev) into head subsets of G30.
Conditions: base, G30, G30-T2, G30-T5, T2, T5, G30-L17_20, L17_20only, G30-R2_k (5 draws), G30-R5_k (5 draws). Derived from flow_contrast_ceiling.py + flow_heads_headcontrib.py."""
import sys, os, json, argparse, time, hashlib, subprocess, random
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pathway_reg_orders import eval_orders
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--cohort", required=True); ap.add_argument("--sets", required=True)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--resume", action="store_true")
ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out}")
assert sha(a.split) == "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
model, processor, ds = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
layers = model.language_model.model.layers; L = len(layers); vocab = processor.tokenizer.get_vocab(); NH, HD = 32, 128
split = json.load(open(a.split)); TASKS = list(split["tasks"])
IDX = {t: {ds.data_list[i]["data"]["video"]: i for i in reversed(range(len(ds.data_list))) if ds.data_list[i]["task_type"] == t} for t in TASKS}
def examples(task, vid):
    i = IDX[task][vid]; data = ds.data_list[i]["data"]; orig = data["candidates"]; frames = None
    for k, order in enumerate(eval_orders(len(orig))):
        data["candidates"] = [orig[j] for j in order]
        try: ex = ds[i]
        finally: data["candidates"] = orig
        if frames is None: frames = ex["video_pils"]
        yield k, ex, frames
def inputs_for(ex, frames):
    conv = conv_templates["eval_mvbench"].copy(); conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    x = processor(text=conv.get_prompt(), images=frames, return_tensors="pt").to(model.device); x["media_type"] = "video"; return x
@torch.no_grad()
def capture_z(x):
    torch.cuda.empty_cache(); z = {}; hooks = []
    for l in range(L):
        def pre(mod, args, l=l): z[l] = args[0][0, -1].float().clone()
        hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    try: out = model(**x, use_cache=False)
    finally:
        for h in hooks: h.remove()
    return out.logits[0, -1].float(), z
lm = model.language_model; EMB = {}
lm.register_forward_pre_hook(lambda m, args, kwargs: EMB.__setitem__("e", kwargs["inputs_embeds"].detach()) if kwargs.get("inputs_embeds") is not None else None, with_kwargs=True)
@torch.no_grad()
def cont(prefix, last_emb, inject=None):
    hooks = []
    for l, v in (inject or {}).items():
        def pre(mod, args, v=v):
            z = args[0].clone(); z[0, -1] = z[0, -1] + v.to(z.dtype); return (z,) + tuple(args[1:])
        hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    try: out = lm(inputs_embeds=last_emb, past_key_values=prefix, use_cache=True)
    finally:
        for h in hooks: h.remove()
    return out.logits[0, -1].float()
G = [tuple(x) for x in json.load(open(a.sets))["sets"]["G30"]]; Gs = set(G)
T2 = [(19, 4), (20, 28)]; T5 = T2 + [(18, 30), (18, 10), (20, 10)]; assert set(T5) <= Gs
B = [h for h in G if 17 <= h[0] <= 20]; assert len(B) == 10
COND = {"G30": G, "G30-T2": [h for h in G if h not in T2], "G30-T5": [h for h in G if h not in T5], "T2": T2, "T5": T5, "G30-L17_20": [h for h in G if h not in B], "L17_20only": B}
rest5 = [h for h in G if h not in T5]; rest2 = [h for h in G if h not in T2]
for k in range(5):
    COND[f"G30-R5_{k}"] = [h for h in G if h not in set(random.Random(20261225 + k).sample(rest5, 5))]
    COND[f"G30-R2_{k}"] = [h for h in G if h not in set(random.Random(20261235 + k).sample(rest2, 2))]
cohort = [tuple(x) for x in json.load(open(a.cohort))]; cohort = cohort[:a.n] if a.n else cohort
meta = {"script": "flow_necessity_tvb.py", "script_sha256": sha(os.path.abspath(__file__)), "cohort_sha256": sha(a.cohort), "sets_sha256": sha(a.sets), "beta": a.beta, "readout": "fp32_lm_head",
        "torch": torch.__version__, "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(0), "conditions": {k: [list(x) for x in v] for k, v in COND.items()}, "cohort": [list(x) for x in cohort]}
drop = lambda: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)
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
    for k, ex, frames in examples(task, vid):
        letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]; ids = [vocab[x] for x in letters]; g = letters.index(gt)
        _, zr = capture_z(inputs_for(ex, frames[::-1])); full, zf = capture_z(inputs_for(ex, frames))
        emb = EMB["e"]; delta = {l: zf[l] - zr[l] for l in range(L)}
        with torch.no_grad(): prefix = lm(inputs_embeds=emb[:, :-1], use_cache=True).past_key_values
        last = emb[:, -1:]
        def read(lg):
            lp = torch.log_softmax(lg, 0)[ids]; return {"pred": int(lp.argmax()), "m": float(lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max())}
        row = {"order": k, "gold": g, "n_options": len(letters), "base_full": read(full), "base": read(cont(prefix, last)), "parity_maxabs": float((cont(prefix, last) - full).abs().max())}
        for name, hs in COND.items(): row[name] = read(cont(prefix, last, vec(hs, delta)))
        rec["orders"].append(row)
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {i+1}/{len(cohort)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
