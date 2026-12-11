"""Stage 1: temporal activation injection (arXiv 2610.01595) on LLaVA-NeXT-7B-Video-FT. Protocol: experiments/2026-12-11_stage1_tai_protocol.md.
h_l = output of decoder layer l (0-based) at the last position. tau = h_fwd - h_rev at L_src; for every l > L_src: h_l += beta * w_l * tau,
w_l = mean_tauhat[l] / mean_tauhat[L_src], tauhat_l = ||h_fwd - h_rev|| / ||h_fwd||. Reversed input = the 8 sampled frames in reverse order.
Modes: profile (label-free, writes per-layer tauhat) | eval (all option orders; baseline + each beta, optional random-direction control).
Usage: flow_tai.py --mode profile --out P.json [--per_task 10]
       flow_tai.py --mode eval --part dev|test --profile P.json --l_src L --betas 0.2,0.4 [--random_beta 0.4] --out RUN.jsonl [--n N] [--resume]"""
import sys, os, json, argparse, time, hashlib, subprocess
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pathway_reg_orders import eval_orders

ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["profile", "eval"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--part", choices=["dev", "test"], default="dev"); ap.add_argument("--per_task", type=int, default=10); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--profile", default=""); ap.add_argument("--l_src", type=int, default=-1); ap.add_argument("--betas", default=""); ap.add_argument("--random_beta", type=float, default=0.0)
ap.add_argument("--resume", action="store_true"); ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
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
split = json.load(open(a.split)); TASKS = list(split["tasks"])
IDX = {t: {ds.data_list[i]["data"]["video"]: i for i in reversed(range(len(ds.data_list))) if ds.data_list[i]["task_type"] == t} for t in TASKS}

def examples(task, vid, orders_wanted=None):
    """Yield (order index, example) for each evaluation option order; the video is decoded once."""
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
def forward(x, inject=None):
    """Return (logits at last position, {layer: last-position output}). inject = (l_src, h_rev_src, beta, w, noise_seed|None)."""
    torch.cuda.empty_cache(); got = {}; state = {}
    def hook(l):
        def f(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            if inject is not None:
                l_src, h_rev, beta, w, seed = inject
                if l == l_src:
                    tau = h[0, -1].float() - h_rev
                    if seed is not None:
                        g = torch.Generator(device=tau.device).manual_seed(seed); z = torch.randn(tau.shape, generator=g, device=tau.device)
                        tau = z * (tau.norm() / z.norm())
                    state["tau"] = tau
                elif l > l_src:
                    h = h.clone(); h[0, -1] = h[0, -1] + (beta * w[l] * state["tau"]).to(h.dtype)
                    got[l] = h[0, -1].float()
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            got[l] = h[0, -1].float()
        return f
    handles = [layers[l].register_forward_hook(hook(l)) for l in range(L)]
    try: out = model(**x, use_cache=False)
    finally:
        for h in handles: h.remove()
    return out.logits[0, -1].float(), got

meta = {"script": "flow_tai.py", "mode": a.mode, "script_sha256": sha(os.path.abspath(__file__)), "split_sha256": sha(a.split), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")),
        "readout": "fp32_lm_head", "num_frames": 8, "pooling_shape": list(pooling), "num_layers": L, "torch": torch.__version__, "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(0)}
drop = lambda: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)

if a.mode == "profile":
    ratios = []; used = []
    for t in TASKS:
        for vid in split["tasks"][t]["dev"][:a.per_task]:
            for _, ex, frames in examples(t, vid, orders_wanted=1):
                _, f = forward(inputs_for(ex, frames)); _, r = forward(inputs_for(ex, frames[::-1]))
                ratios.append([float((f[l] - r[l]).norm() / f[l].norm()) for l in range(L)]); used.append([t, vid])
            if len(used) % 5 == 0: drop(); print(len(used), flush=True)
    mean = [sum(r[l] for r in ratios) / len(ratios) for l in range(L)]
    with open(a.out, "x") as f: json.dump({"meta": meta, "used": used, "mean_tauhat": mean, "per_example": ratios}, f)
    print("mean tauhat by layer:", [round(x, 4) for x in mean])
    sys.exit(0)

prof = json.load(open(a.profile))["mean_tauhat"]; assert len(prof) == L and 0 <= a.l_src < L - 1
w = [x / prof[a.l_src] for x in prof]
betas = [float(b) for b in a.betas.split(",")]
cohort = [(t, v) for t in TASKS for v in (split["tasks"][t][a.part][:a.n] if a.n else split["tasks"][t][a.part])]
meta.update({"part": a.part, "l_src": a.l_src, "betas": betas, "random_beta": a.random_beta, "profile_sha256": sha(a.profile), "cohort": [list(x) for x in cohort]})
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
    rec = {"task": task, "video": vid, "orders": []}
    for k, ex, frames in examples(task, vid):
        letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]; ids = [vocab[x] for x in letters]; g = letters.index(gt)
        x = inputs_for(ex, frames); _, rev = forward(inputs_for(ex, frames[::-1])); h_rev = rev[a.l_src]
        def read(logits):
            lp = torch.log_softmax(logits, 0)[ids]
            return {"pred": int(lp.argmax()), "m": float(lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max())}
        base_logits, base_h = forward(x)
        row = {"order": k, "gold": g, "n_options": len(letters), "tauhat_src": float((base_h[a.l_src] - h_rev).norm() / base_h[a.l_src].norm()), "base": read(base_logits)}
        for b in betas: row[f"beta{b:g}"] = read(forward(x, (a.l_src, h_rev, b, w, None))[0])
        if a.random_beta:
            seed = int(hashlib.sha256(f"{task}|{vid}|{k}".encode()).hexdigest()[:12], 16)
            row["random"] = read(forward(x, (a.l_src, h_rev, a.random_beta, w, seed))[0])
        if i == 0 and k == 0:  # injection check: beta = 0 must leave the logits unchanged
            assert torch.allclose(forward(x, (a.l_src, h_rev, 0.0, w, None))[0], base_logits, atol=1e-4)
        rec["orders"].append(row)
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {i+1}/{len(cohort)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
