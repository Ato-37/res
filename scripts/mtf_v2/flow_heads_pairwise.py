"""PAIRWISE follow-up (experiments/2026-12-22_pairwise_tvbench_plan.md): each question reduced to gold vs ONE randomly drawn distractor (seed fixed per (task, video)), both orders. Derived from flow_heads_gradeval.py. Original docstring: Evaluation of frozen gradient-search sets (protocol experiments/2026-12-21_grad_search_protocol.md); R* sets injected norm-matched to the paired reference set (R<name> -> <name>); restricted to 2-option tasks via --tasks. Original docstring: Stage 2: head-restricted injection of the order-dependent part of attention output. Protocol: experiments/2026-12-17_stage2_heads_protocol.md.
z_l = input of o_proj at the last position (32 heads x 128). For a head set S: z_l[h] += beta * (z_fwd_l[h] - z_rev_l[h]) for (l,h) in S, applied in the
normal forward pass; z_fwd/z_rev come from clean forward passes with the original / frame-reversed input (8 frames).
Modes: profile (label-free: per-head ||dc||/||h|| over 50 dev videos -> frozen head sets JSON) | eval (all option orders; base + each head set).
Usage: flow_heads.py --mode profile --out SETS.json
       flow_heads.py --mode eval --part dev|test --sets SETS.json --beta 1.0 --out RUN.jsonl [--n N] [--resume]"""
import sys, os, json, argparse, time, hashlib, subprocess, random
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pathway_reg_orders import eval_orders

ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["profile", "eval"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--part", choices=["dev", "test"], default="dev"); ap.add_argument("--per_task", type=int, default=10); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--sets", default=""); ap.add_argument("--cohort", default=""); ap.add_argument("--tasks", default="Action Antonym,Action Sequence,Scene Transition"); ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--resume", action="store_true"); ap.add_argument("--pair_seed", type=int, default=20261223)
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

PICK = {}
def examples(task, vid, orders_wanted=None):
    i = IDX[task][vid]; data = ds.data_list[i]["data"]; orig = data["candidates"]; frames = None
    gold = data["answer"]; wrong = [c for c in orig if c != gold]; assert len(wrong) == len(orig) - 1 and len(orig) >= 3
    seed = int(hashlib.sha256(f"{a.pair_seed}|{task}|{vid}".encode()).hexdigest()[:12], 16); dis = wrong[random.Random(seed).randrange(len(wrong))]
    pair = [gold, dis]; orders = [[0, 1], [1, 0]]; PICK[(task, vid)] = dis
    for k, order in enumerate(orders if orders_wanted is None else orders[:orders_wanted]):
        data["candidates"] = [pair[j] for j in order]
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

meta = {"script": "flow_heads_pairwise.py", "mode": a.mode, "script_sha256": sha(os.path.abspath(__file__)), "split_sha256": sha(a.split), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")),
        "readout": "fp32_lm_head", "num_frames": 8, "num_layers": L, "torch": torch.__version__, "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(0)}
drop = lambda: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)

if a.mode == "profile":
    score = torch.zeros(L, NH); n = 0; used = []
    for t in TASKS:
        for vid in split["tasks"][t]["dev"][:a.per_task]:
            for _, ex, frames in examples(t, vid, orders_wanted=1):
                _, cf = forward(inputs_for(ex, frames), capture=True); _, cr = forward(inputs_for(ex, frames[::-1]), capture=True)
                for l in range(L):
                    dz = (cf["z"][l] - cr["z"][l]).view(NH, HD); W = layers[l].self_attn.o_proj.weight.float().view(-1, NH, HD)  # [4096, NH, HD]
                    dc = torch.einsum("ohd,hd->ho", W, dz)  # per-head change of the residual contribution
                    score[l] += (dc.norm(dim=1) / cf["h"][l].norm()).cpu()
                n += 1; used.append([t, vid])
            drop(); print(n, flush=True)
    score /= n
    heads = sorted(((l, h) for l in range(L) for h in range(NH)), key=lambda p: (-float(score[p[0], p[1]]), p))
    AA10 = [tuple(map(int, s.split("-"))) for s in "20-28,19-4,18-9,17-13,18-30,15-5,18-10,16-3,20-10,16-30".split(",")]
    D10, D100 = heads[:10], heads[:100]
    B_all = [(l, h) for l in range(17, L) for h in range(NH)]
    def matched(S, seed):
        """Random heads (not in S) with the same per-layer counts; if a layer has too few free heads, the overflow goes to the nearest layers with free heads."""
        rr = random.Random(seed); S = set(S); need = {}
        for l, _ in S: need[l] = need.get(l, 0) + 1
        free = {l: [h for h in range(NH) if (l, h) not in S] for l in range(L)}; taken = {l: 0 for l in range(L)}; out = []; overflow = 0
        for l in sorted(need):
            k = min(need[l], len(free[l])); overflow += need[l] - k; taken[l] = k
        for l in sorted(need):
            if overflow == 0: break
            for l2 in sorted(range(L), key=lambda x: (abs(x - l), x)):
                room = len(free[l2]) - taken[l2]; add = min(room, overflow); taken[l2] += add; overflow -= add
                if overflow == 0: break
        for l in range(L):
            if taken[l]: out += [(l, h) for h in rr.sample(free[l], taken[l])]
        assert len(out) == len(S); return out
    sets = {"B_all": B_all, "C": AA10, "D10": D10, "D100": D100, "E_C": matched(AA10, 101), "E_D10": matched(D10, 102), "E_D100": matched(D100, 103)}
    assert all(len(set(v)) == len(v) for v in sets.values()) and not set(sets["E_C"]) & set(AA10) and not set(sets["E_D10"]) & set(D10) and not set(sets["E_D100"]) & set(D100)
    out = {"meta": meta, "used": used, "n_profile": n, "score_def": "mean over profile examples of ||W_O[:,h] (z_fwd-z_rev)[h]|| / ||h_fwd,l||", "match_seeds": {"E_C": 101, "E_D10": 102, "E_D100": 103},
           "sets": {k: [list(x) for x in v] for k, v in sets.items()}, "d_scores_top10": [[l, h, float(score[l, h])] for l, h in D10]}
    with open(a.out, "x") as f: json.dump(out, f)
    print({k: len(v) for k, v in sets.items()}); print("D10", D10); sys.exit(0)

S = json.load(open(a.sets))["sets"]; names = list(S)
cohort = [tuple(x) for x in json.load(open(a.cohort))] if a.cohort else [(t, v) for t in a.tasks.split(",") for v in (split["tasks"][t][a.part][:a.n] if a.n else split["tasks"][t][a.part])]
meta.update({"pair_seed": a.pair_seed, "tasks": a.tasks, "part": a.part, "beta": a.beta, "sets_sha256": sha(a.sets), "sets": names, "cohort": [list(x) for x in cohort], "cohort_sha256": sha(a.cohort) if a.cohort else ""})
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

t0 = time.time()
for i, (task, vid) in enumerate(cohort):
    if i % 3 == 0: drop()
    if (task, vid) in done: continue
    rec = {"task": task, "video": vid, "orders": []}
    for k, ex, frames in examples(task, vid):
        letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]; ids = [vocab[x] for x in letters]; g = letters.index(gt)
        x = inputs_for(ex, frames); _, cr = forward(inputs_for(ex, frames[::-1]), capture=True); base_logits, cf = forward(x, capture=True)
        delta = {l: cf["z"][l] - cr["z"][l] for l in range(L)}
        def read(logits):
            lp = torch.log_softmax(logits, 0)[ids]
            return {"pred": int(lp.argmax()), "m": float(lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max())}
        row = {"order": k, "gold": g, "n_options": len(letters), "base": read(base_logits)}
        for name in names:
            if name.startswith("R"):
                inj, sc = {}, []
                ref = S[name[1:]]
                for l in sorted({l for l, _ in ref}):
                    hs = sorted(h for ll, h in ref if ll == l); rs = sorted(h for ll, h in S[name] if ll == l); v = torch.zeros(NH * HD, device=model.device)
                    for h, h2 in zip(hs, rs):
                        dn = delta[l][h * HD:(h + 1) * HD].norm(); d2 = delta[l][h2 * HD:(h2 + 1) * HD]; s_ = float(dn / (d2.norm() + 1e-12)); sc.append(s_); v[h2 * HD:(h2 + 1) * HD] = d2 * s_
                    inj[l] = a.beta * v
                row[name] = read(forward(x, inject=inj)[0]); row["scale_" + name] = sorted(sc)[len(sc) // 2]
            else: row[name] = read(forward(x, inject={l: a.beta * m * delta[l] for l, m in masks[name].items()})[0])
        if i == 0 and k == 0:  # no-op check: zero injection leaves logits unchanged; real injection changes them
            assert torch.allclose(forward(x, inject={l: 0 * m * delta[l] for l, m in masks[names[0]].items()})[0], base_logits, atol=1e-4)
            print("max logit change by B_all injection:", float((forward(x, inject={l: a.beta * m * delta[l] for l, m in masks[names[0]].items()})[0] - base_logits).abs().max()), flush=True)
        rec["orders"].append(row)
    rec["distractor"] = PICK[(task, vid)]; fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {i+1}/{len(cohort)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
