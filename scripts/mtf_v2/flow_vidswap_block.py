"""VIDEO-SWAP STAGE 2: q2l head knockout measured by the 2x2 cross-match accuracy. Plan: experiments/2026-12-29_video_swap_plan.md (stage 2).
Per item i (one task per run) with its first stage-1 negative j: S(i,vi), S(i,vj), S(j,vj), S(j,vi) under each condition. Blocking: rows that predict the answer tokens
(last prompt token + every gold token except the last) -> question keys, in the chosen heads, layers 15-24, first (prefill) forward only. Local output (answer text is not stored, only scores)."""
import sys, os, json, argparse, time, hashlib, subprocess, random
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--task", required=True); ap.add_argument("--stage1", required=True); ap.add_argument("--sets", required=True)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--nrand", type=int, default=3); ap.add_argument("--resume", action="store_true")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out}")
import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import find_token_range
from headblock_masks import block_rows
model, processor, ds = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench_open_ended", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
tok = processor.tokenizer; enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]; layers = model.language_model.model.layers; NH = 32; MIN = torch.finfo(model.dtype).min
image_token_index = model.config.image_token_index
SETS = json.load(open(a.sets)); TOP = [tuple(x) for x in SETS["q2l"]["top"]]; QL = range(15, 25); byl = {}
for l, h in TOP: byl.setdefault(l, []).append(h)
COND = {"base": {}, "q2l_all": {l: None for l in QL}, "q2l_top10": {l: hs for l, hs in byl.items()}}
for r in range(a.nrand):
    rng = random.Random(20261228 + r); COND[f"q2l_rand{r}"] = {l: rng.sample([h for h in range(NH) if (l, h) not in set(TOP)], len(hs)) for l, hs in byl.items()}
idx = {}; gold = {}
for i, e in enumerate(ds.data_list):
    k = (e["task_type"], e["data"]["video"])
    if e["task_type"] == a.task and k not in idx: idx[k] = i; gold[k] = e["data"]["answer"].lower().strip()
S1 = [json.loads(l) for l in open(a.stage1) if l.strip()]; s1meta = S1[0]["meta"]
work = [(r["task"], r["video"], r["negs"][0]["j"], r) for r in S1[1:] if r["task"] == a.task and r["negs"]]
if a.n: work = work[:a.n]
meta = {"script": "flow_vidswap_block.py", "script_sha256": sha(os.path.abspath(__file__)), "masks_sha256": sha(os.path.join(HERE, "headblock_masks.py")), "stage1_script_sha256": s1meta["script_sha256"],
        "sets_sha256": sha(a.sets), "task": a.task, "n": len(work), "readout": "fp32_lm_head", "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "conditions": {k: {str(l): v for l, v in c.items()} for k, c in COND.items()}, "plan": "experiments/2026-12-29_video_swap_plan.md", "neg": "first stage-1 negative per item (K=1)"}
drop = lambda: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)
done = set()
if a.resume and os.path.exists(a.out):
    lines = open(a.out).read().split("\n")
    if json.loads(lines[0])["meta"] != json.loads(json.dumps(meta)): raise SystemExit("resume meta mismatch")
    good = [lines[0]]
    for line in lines[1:]:
        try: r = json.loads(line); done.add(r["video"]); good.append(line)
        except (ValueError, KeyError): pass
    with open(a.out + ".tmp", "w") as f: f.write("\n".join(good) + "\n")
    os.replace(a.out + ".tmp", a.out); fo = open(a.out, "a")
else:
    fo = open(a.out, "x"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()
exc = {}
def get_ex(k):
    if k not in exc:
        if len(exc) > 40: exc.clear()
        exc[k] = ds[idx[k]]
    return exc[k]
@torch.no_grad()
def S(text_k, frames, spec):
    ex = get_ex(text_k); g_ = gold[text_k]
    conv = conv_templates["eval_mvbench_open_ended"].copy(); conv.user_query(ex["question"], None, None, is_mm=True); conv.assistant_response(ex["answer_prompt"])
    prompt = conv.get_prompt(); base = enc(prompt); full = enc(prompt + " " + g_); assert full[:len(base)] == base and len(full) > len(base); gids = full[len(base):]
    x = processor(text=prompt + " " + g_, images=frames, return_tensors="pt").to(model.device); x["media_type"] = "video"; x.pop("labels", None)
    ids = x["input_ids"][0]; assert ids[-len(gids):].tolist() == gids
    ph = torch.where(ids == image_token_index)[0].item(); nvis = 8 * 144; n = ids.shape[0] + nvis - 1; G = len(gids)
    s, e = find_token_range(tok, ids, ex["question"]); assert s > -1; q = [t + nvis - 1 for t in range(s, e)]; rows = list(range(n - G - 1, n - 1)); assert q[0] > ph + nvis and q[-1] < rows[0]
    saved = {}
    def wrap(fn, heads):
        def w(*args, **kw):
            if kw["position_ids"].size(-1) == kw["attention_mask"].size(-1): kw["attention_mask"] = block_rows(kw["attention_mask"], NH, heads, rows, q, MIN)
            return fn(*args, **kw)
        return w
    for l, hs in spec.items(): saved[l] = layers[l].self_attn.forward; layers[l].self_attn.forward = wrap(saved[l], hs)
    torch.cuda.empty_cache()
    try: lg = model(**x, use_cache=False).logits[0, -(G + 1):].float()
    finally:
        for l, f in saved.items(): layers[l].self_attn.forward = f
    lp = torch.log_softmax(lg[:-1], -1); return float(lp[torch.arange(G), torch.tensor(gids, device=lp.device)].sum())
cache = {}
def Sc(cn, tk, fk):
    key = (cn, tk, fk)
    if key not in cache: cache[key] = S(tk, get_ex(fk)["video_pils"], COND[cn])
    return cache[key]
t0 = time.time()
for n_, (task, vid, jv, r1) in enumerate(work):
    if vid in done: continue
    if n_ % 5 == 0: drop()
    k = (task, vid); kj = (task, jv); rec = {"task": task, "video": vid, "j": jv, "stage1": {"s_ii": r1["s_ii"], "s_ij": r1["negs"][0]["s_ij"], "s_jj": r1["negs"][0]["s_jj"], "s_ji": r1["negs"][0]["s_ji"]}}
    for cn in COND: rec[cn] = {"s_ii": Sc(cn, k, k), "s_ij": Sc(cn, k, kj), "s_jj": Sc(cn, kj, kj), "s_ji": Sc(cn, kj, k)}
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {n_+1}/{len(work)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
