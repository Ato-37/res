"""Stage 2b (controls): see experiments/2026-12-18_stage2b_controls_protocol.md. Based on flow_heads.py.
Old doc: head-restricted injection of the order-dependent part of attention output. Protocol: experiments/2026-12-17_stage2_heads_protocol.md.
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
ap.add_argument("--part", choices=["dev", "test"], default="dev"); ap.add_argument("--per_task", type=int, default=10); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--sets", default=""); ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--resume", action="store_true")
ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out}")
assert sha(a.split) == "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"

import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset

pooling = (8, 12, 12)
model, processor, ds = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=pooling, force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
layers = model.language_model.model.layers; L = len(layers); vocab = processor.tokenizer.get_vocab()
NH, HD = 32, 128; assert layers[0].self_attn.o_proj.in_features == NH * HD
split = json.load(open(a.split)); TASKS = list(split["tasks"])
IDX = {t: {ds.data_list[i]["data"]["video"]: i for i in reversed(range(len(ds.data_list))) if ds.data_list[i]["task_type"] == t} for t in TASKS}

def examples(task, vid, orders_wanted=None):
    i = IDX[task][vid]; data = ds.data_list[i]["data"]; orig = data["candidates"]; frames = None
    orders = eval_orders(len(orig))
    for k, order in enumerate(orders if orders_wanted is None else orders[:orders_wanted]):
        data["candidates"] = [orig[j] for j in order]
        try: ex = ds[i]
        finally: data["candidates"] = orig
        if frames is None: frames = ex["video_pils"]
        yield k, ex, frames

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

meta = {"script": "flow_heads.py", "mode": a.mode, "script_sha256": sha(os.path.abspath(__file__)), "split_sha256": sha(a.split), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")),
        "readout": "fp32_lm_head", "num_frames": 8, "num_layers": L, "torch": torch.__version__, "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(0)}
drop = lambda: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)


S = json.load(open(a.sets))["sets"]
C = [tuple(x) for x in S["C"]]; EC = [tuple(x) for x in S["E_C"]]
assert sorted(l for l, _ in C) == sorted(l for l, _ in EC)
cohort = [(t, v) for t in TASKS for v in (split["tasks"][t][a.part][:a.n] if a.n else split["tasks"][t][a.part])]
byTask = {t: [v for tt, v in cohort if tt == t] for t in TASKS}
donor_of = lambda t, v: byTask[t][byTask[t].index(v) - 1]  # previous video of the same task (ring)
names = ["C", "C_dir", "C_vid", "E_norm", "D90", "E_D90"]
meta.update({"part": a.part, "beta": a.beta, "sets_sha256": sha(a.sets), "conditions": names, "cohort": [list(x) for x in cohort]})
def mask_of(hs):
    m = {}
    for l, h in hs:
        m.setdefault(l, torch.zeros(NH, HD)); m[l][h] = 1
    return {l: v.reshape(-1).to(model.device) for l, v in m.items()}
M = {k: mask_of([tuple(x) for x in S[k]]) for k in ("C", "D90", "E_D90")}
sl = lambda h: slice(h * HD, (h + 1) * HD)
Cby, ECby = {}, {}
for (l, h) in sorted(C): Cby.setdefault(l, []).append(h)
for (l, h) in sorted(EC): ECby.setdefault(l, []).append(h)

def deltas_for(task, vid):
    """Order-dependent part (z_fwd - z_rev) for every option order of a video, plus base logits/reads are not needed here."""
    out = []
    for k, ex, frames in examples(task, vid):
        _, cr = forward(inputs_for(ex, frames[::-1]), capture=True); _, cf = forward(inputs_for(ex, frames), capture=True)
        out.append({l: cf["z"][l] - cr["z"][l] for l in range(L)})
    return out
memo = {}
def delta_of(task, vid):
    if (task, vid) not in memo:
        if len(memo) > 3: memo.pop(next(iter(memo)))
        memo[(task, vid)] = deltas_for(task, vid)
    return memo[(task, vid)]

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

t0 = time.time()
for i, (task, vid) in enumerate(cohort):
    if i % 3 == 0: drop()
    if (task, vid) in done: continue
    dv = delta_of(task, donor_of(task, vid))  # order-dependent parts of the donor video (same task, same option-order index)
    rec = {"task": task, "video": vid, "donor": donor_of(task, vid), "orders": []}
    for k, ex, frames in examples(task, vid):
        letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]; ids = [vocab[x] for x in letters]; g = letters.index(gt)
        x = inputs_for(ex, frames); _, cr = forward(inputs_for(ex, frames[::-1]), capture=True); base_logits, cf = forward(x, capture=True)
        delta = {l: cf["z"][l] - cr["z"][l] for l in range(L)}
        if k == 0: memo.setdefault((task, vid), []).clear()
        memo.setdefault((task, vid), []).append(delta)
        assert len(dv) > k
        def read(logits):
            lp = torch.log_softmax(logits, 0)[ids]
            return {"pred": int(lp.argmax()), "m": float(lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max())}
        inj = {}
        inj["C"] = {l: a.beta * m * delta[l] for l, m in M["C"].items()}
        inj["D90"] = {l: a.beta * m * delta[l] for l, m in M["D90"].items()}
        inj["E_D90"] = {l: a.beta * m * delta[l] for l, m in M["E_D90"].items()}
        inj["C_vid"] = {l: a.beta * m * dv[k][l] for l, m in M["C"].items()}
        gen = torch.Generator(device=model.device).manual_seed(int(hashlib.sha256(f"{task}|{vid}|{k}|dir".encode()).hexdigest()[:12], 16))
        cd, en, scale = {}, {}, []
        for l in sorted(Cby):
            v = torch.zeros(NH * HD, device=model.device); w = torch.zeros(NH * HD, device=model.device)
            for h, h2 in zip(Cby[l], ECby[l]):
                dn = delta[l][sl(h)].norm(); r = torch.randn(HD, generator=gen, device=model.device); v[sl(h)] = r * (dn / r.norm())
                d2 = delta[l][sl(h2)]; s = float(dn / (d2.norm() + 1e-12)); scale.append(s); w[sl(h2)] = d2 * s
            cd[l] = a.beta * v; en[l] = a.beta * w
        inj["C_dir"], inj["E_norm"] = cd, en
        row = {"order": k, "gold": g, "n_options": len(letters), "base": read(base_logits), "enorm_scale_median": sorted(scale)[len(scale) // 2]}
        for name in names: row[name] = read(forward(x, inject=inj[name])[0])
        if i == 0 and k == 0:
            assert torch.allclose(forward(x, inject={l: 0 * v for l, v in inj["C"].items()})[0], base_logits, atol=1e-4)
        rec["orders"].append(row)
    while len(memo) > 3: memo.pop(next(iter(memo)))
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {i+1}/{len(cohort)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
