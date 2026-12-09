"""Protected-head effective-pathway mix (protocol: experiments/2026-12-09_pathway_mix_protected_protocol.md).
Same as flow_pathway_mix.py, but the 10 frozen q2l top heads (results/mtf_attention_control_sets_20261205.json) always keep their last<-question edges
(per-head mask [1,H,n,n], built lazily per layer); all other heads use the pooled random mix exactly as before (same generators -> paired with the old mix).
Original docstring: Effective-pathway mix experiment (protocol: experiments/2026-12-08_pathway_mix_protocol.md).
Same prompt, token ranges and masks as the official analysis/effective_pathway_analysis.py (target effective-pathway-7b),
Action Antonym, all questions, paired per question with the stored 2026-11-09 reproduction.
Conditions: full, effective, mix{seed} (30/43 of the kept edges from the effective pathway + 13/43 random from outside, same total),
random{seed} (official random blocking, ratio matched to this question's effective kept fraction).
Usage: flow_pathway_mix.py --out OUT.jsonl [--n 0] [--done_from A,B]"""
import sys, os, json, argparse, time, hashlib, subprocess
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=0); ap.add_argument("--done_from", default="")
ap.add_argument("--share", type=float, default=30 / 43); ap.add_argument("--sets", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "mtf_attention_control_sets_20261205.json")); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out): raise SystemExit(f"exists {a.out}")
import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import (precompute_attention_masks, precompute_random_block_attention_masks, find_token_range,
                                                find_inter_frame_block_ranges, _set_block_attn_hooks, _remove_wrapper)
from pathway_mix_masks import region, mix_keep_masks

model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
lm_head = next(m for n, m in model.named_modules() if n.endswith("lm_head")); store = {}
lm_head.register_forward_pre_hook(lambda mod, args: store.__setitem__("h", args[0][0, -1].detach()))  # fp32 margin next to the official bf16 answer
L = model.config.text_config.num_hidden_layers; vocab = processor.tokenizer.get_vocab(); dev = model.device
indices = [i for i, e in enumerate(dataset.data_list) if e["task_type"] == "Action Antonym"]
if a.n: indices = indices[:a.n]
conds = ["full", "effective"] + [f"mixP{s}" for s in range(a.seeds)]
TOP = [tuple(x) for x in json.load(open(a.sets))["q2l"]["top"]]; PROT = {}
for _l, _h in TOP: PROT.setdefault(_l, []).append(_h)
meta = {"script": "flow_pathway_mix.py", "script_sha256": sha(os.path.abspath(__file__)), "masks_sha256": sha(os.path.join(HERE, "pathway_mix_masks.py")),
        "official_sha256": sha(os.path.expanduser("~/external/map-the-flow-fast/analysis/effective_pathway_analysis.py")), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")),
        "task": "Action Antonym", "protected_heads": TOP, "sets_sha256": sha(a.sets), "share": a.share, "seeds": a.seeds, "conds": conds, "n": len(indices), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
done = set()
for p in [x for x in a.done_from.split(",") if x]:
    lines = open(p).read().split("\n"); m0 = json.loads(lines[0])["meta"]
    for k in ("script_sha256", "masks_sha256", "sets_sha256", "share", "seeds", "model_config_sha256", "torch", "gpu"):
        if m0[k] != meta[k]: raise SystemExit(f"done_from meta mismatch on {k}")
    for line in lines[1:]:
        try: done.add(json.loads(line)["data_id"])
        except (ValueError, KeyError): pass
fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644); fo = os.fdopen(fd, "w"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

def additive(keep):
    return torch.where(keep, 0.0, torch.finfo(model.dtype).min).to(model.dtype)[None, None]

H = model.config.text_config.num_attention_heads
def run_protected(inputs, keeps, P):
    """keeps: per-layer bool [n,n] pooled mix keep-masks; heads in PROT[l] additionally keep the cells P (last<-question). Per-head masks are built lazily."""
    layers = model.language_model.model.layers; saved = {}
    def wrap(fn, l):
        def w(*args, **kw):
            if kw["position_ids"].size(-1) == kw["attention_mask"].size(-1):
                base = additive(keeps[l])
                if l in PROT:
                    n_ = keeps[l].shape[-1]; m = base.expand(1, H, n_, n_).clone(); m[:, PROT[l]] = additive(keeps[l] | P)
                    kw["attention_mask"] = m
                else: kw["attention_mask"] = base
            return fn(*args, **kw)
        return w
    for l in range(L): saved[l] = layers[l].self_attn.forward; layers[l].self_attn.forward = wrap(saved[l], l)
    return saved, layers

@torch.no_grad()
def run(inputs, masks, letters, gt, keeps=None, P=None):
    torch.cuda.empty_cache()
    if keeps is not None: saved, layers = run_protected(inputs, keeps, P); hooks = None
    else: hooks = _set_block_attn_hooks(model, masks, None, "llava") if masks is not None else None
    try: out = model(**inputs, use_cache=False)
    finally:
        if hooks is not None: _remove_wrapper(model, hooks, "llava")
        if keeps is not None:
            for l, f in saved.items(): layers[l].self_attn.forward = f
    answer = processor.tokenizer.decode([int(out.logits[0, -1].argmax())])
    lp = torch.log_softmax(F.linear(store["h"].float(), lm_head.weight.float()), 0)
    m = float(lp[vocab[gt]] - max(lp[vocab[x]] for x in letters if x != gt))
    return {"answer": answer, "correct": answer.lower() == gt.lower(), "m": m}

t0 = time.time()
for k, idx in enumerate(indices):
    if k % 4 == 0: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)
    if idx in done: continue
    ex = dataset[idx]
    conv = conv_templates["eval_mvbench"].copy(); conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(dev); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == model.config.image_token_index)[0].item(); nvis = 8 * 144
    vision = [ph + x for x in range(nvis)]; n = ids.shape[0] + nvis - 1; last = n - 1
    s, e = find_token_range(processor.tokenizer, ids, ex["question"]); assert s > -1; question = [x + nvis - 1 for x in range(s, e)]
    gt = ex["answer"][1]; letters = list("ABCD"[:1 + len(ex["false_options"])])
    q_lists, k_lists = find_inter_frame_block_ranges(vision, num_frames=8, num_vis_one_frame=144, vis_start_id=ph)
    IF, VQ, QL = range(5, 15), range(5, 20), range(15, 25)   # effective-pathway-7b, as in the official script
    mapping = [(k_lists, q_lists, [i for i in range(L) if i not in IF]), ([vision], [question], [i for i in range(L) if i not in VQ]),
               ([question], [[last]], [i for i in range(L) if i not in QL]), ([[last]], [[last]], range(L)), ([vision], [[last]], range(L)),
               ([vision], [vision], range(VQ[-1] + 1, L)), ([question], [question], range(QL[-1] + 1, L))]
    cache = {}; eff = []
    for l in range(L):
        key = tuple(l in layers for _, _, layers in mapping)
        if key not in cache:
            keys, queries = [], []
            for (ks, qs, layers), on in zip(mapping, key):
                if on: keys.extend(ks); queries.extend(qs)
            cache[key] = precompute_attention_masks(n, 1, queries, keys, model.dtype, dev)[0, 0] == 0
        eff.append(cache[key])
    base = n * (n + 1) // 2; kept = [int(x.sum()) for x in eff]; frac = sum(kept) / (base * L)
    R = region(n, ph, dev); rec = {"data_id": idx, "video": os.path.basename(ex["video_path"]), "gt": gt, "ntoks": n, "effective_kept_pct": 100 * frac, "cond": {}, "kept_pct": {}}
    rec["cond"]["full"] = run(inputs, None, letters, gt); rec["kept_pct"]["full"] = 100.0
    rec["cond"]["effective"] = run(inputs, [additive(x) for x in eff], letters, gt); rec["kept_pct"]["effective"] = 100 * frac
    P = torch.zeros(n, n, dtype=torch.bool, device=dev); P[last, question] = True
    assert all(bool(((x & P) == P).all()) for l, x in enumerate(eff) if l in PROT), "protected cells must belong to the effective pathway"
    for seed in range(a.seeds):
        gens = lambda l, seed=seed: torch.Generator(device=dev).manual_seed(seed * 1_000_000 + idx * 100 + l)
        mix = mix_keep_masks(eff, R, a.share, gens)
        kept = sum(int(x.sum()) * (H - len(PROT.get(l, []))) + int((x | P).sum()) * len(PROT.get(l, [])) for l, x in enumerate(mix)) / H
        rec["kept_pct"][f"mixP{seed}"] = 100 * kept / (base * L)
        rec["effective_pct_in_mix"] = 100 * sum(int((m & e).sum()) for m, e in zip(mix, eff)) / (base * L)
        rec["protected_cells_removed_in_pooled_mix"] = sum(int((P & ~mix[l]).sum()) for l in PROT)
        rec["cond"][f"mixP{seed}"] = run(inputs, None, letters, gt, keeps=mix, P=P); del mix
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {k+1}/{len(indices)} done", flush=True)
fo.close(); print("done", time.time() - t0)
