"""Effective-pathway mix experiment (protocol: experiments/2026-12-08_pathway_mix_protocol.md).
Same prompt, token ranges and masks as the official analysis/effective_pathway_analysis.py (target effective-pathway-7b),
Action Antonym, all questions, paired per question with the stored 2026-11-09 reproduction.
Conditions: full, effective, mix{seed} (30/43 of the kept edges from the effective pathway + 13/43 random from outside, same total),
random{seed} (official random blocking, ratio matched to this question's effective kept fraction).
Usage: flow_pathway_mix.py --out OUT.jsonl [--n 0] [--done_from A,B]"""
import sys, os, json, argparse, time, hashlib, subprocess
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=0); ap.add_argument("--done_from", default="")
ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--phi", type=float, default=13 / 43)
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out): raise SystemExit(f"exists {a.out}")
import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import (precompute_attention_masks, precompute_random_block_attention_masks, find_token_range,
                                                find_inter_frame_block_ranges, _set_block_attn_hooks, _remove_wrapper)
from pathway_mix_masks import region
from pathway_sep_masks import typed_cells, union, swap_within_layer

model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
lm_head = next(m for n, m in model.named_modules() if n.endswith("lm_head")); store = {}
lm_head.register_forward_pre_hook(lambda mod, args: store.__setitem__("h", args[0][0, -1].detach()))
L = model.config.text_config.num_hidden_layers; vocab = processor.tokenizer.get_vocab(); dev = model.device
indices = [i for i, e in enumerate(dataset.data_list) if e["task_type"] == "Action Antonym"]
if a.n: indices = indices[:a.n]
TYPES = ["IF", "VQ", "QL"]
conds = ["full", "effective"] + [f"swapA{s_}" for s_ in range(a.seeds)] + [f"swapP{s_}" for s_ in range(a.seeds)] + [f"random{s_}" for s_ in range(a.seeds)]
meta = {"script": "flow_pathway_swap.py", "script_sha256": sha(os.path.abspath(__file__)), "masks_sha256": sha(os.path.join(HERE, "pathway_sep_masks.py")),
        "mix_masks_sha256": sha(os.path.join(HERE, "pathway_mix_masks.py")),
        "official_sha256": sha(os.path.expanduser("~/external/map-the-flow-fast/analysis/effective_pathway_analysis.py")), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")),
        "task": "Action Antonym", "seeds": a.seeds, "phi": a.phi, "conds": conds, "n": len(indices), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "plan": "experiments/2026-12-27_pathway_swap_plan.md"}
done = set()
for p in [x for x in a.done_from.split(",") if x]:
    lines = open(p).read().split("\n"); m0 = json.loads(lines[0])["meta"]
    for k in ("script_sha256", "masks_sha256", "seeds", "model_config_sha256", "torch", "gpu"):
        if m0[k] != meta[k]: raise SystemExit(f"done_from meta mismatch on {k}")
    for line in lines[1:]:
        try: done.add(json.loads(line)["data_id"])
        except (ValueError, KeyError): pass
fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644); fo = os.fdopen(fd, "w"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

def additive(keep):
    return torch.where(keep, 0.0, torch.finfo(model.dtype).min).to(model.dtype)[None, None]

@torch.no_grad()
def run(inputs, keeps, letters, gt):
    torch.cuda.empty_cache()
    hooks = _set_block_attn_hooks(model, [additive(x) for x in keeps], None, "llava") if keeps is not None else None
    try: out = model(**inputs, use_cache=False)
    finally:
        if hooks is not None: _remove_wrapper(model, hooks, "llava")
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
    blocked = {"IF": precompute_attention_masks(n, 1, q_lists, k_lists, model.dtype, dev)[0, 0] != 0,
               "VQ": precompute_attention_masks(n, 1, [question], [vision], model.dtype, dev)[0, 0] != 0,
               "QL": precompute_attention_masks(n, 1, [[last]], [question], model.dtype, dev)[0, 0] != 0}
    T = typed_cells(eff, blocked); R = region(n, ph, dev); base = n * (n + 1) // 2
    cnt = {k_: [int(c.sum()) for c in T[k_]] for k_ in TYPES}
    rec = {"data_id": idx, "video": os.path.basename(ex["video_path"]), "gt": gt, "ntoks": n, "cond": {}, "kept_pct": {}, "swap": {}}
    def go(name, keeps, swap=None):
        rec["cond"][name] = run(inputs, keeps, letters, gt)
        rec["kept_pct"][name] = 100 * sum(int(x.sum()) for x in keeps) / (base * L) if keeps is not None else 100.0
        if swap is not None: rec["swap"][name] = {"requested": int(sum(swap[0])), "achieved": int(sum(swap[1])), "achieved_by_layer": swap[1]}
    go("full", None); go("effective", eff)
    prot = union([T["VQ"], T["QL"]]); frac = sum(int(x.sum()) for x in eff) / (base * L)
    for seed in range(a.seeds):
        gens = lambda l, seed=seed: torch.Generator(device=dev).manual_seed(seed * 1_000_000 + idx * 100 + l)
        m_, rq, gt_ = swap_within_layer(eff, R, a.phi, None, gens); go(f"swapA{seed}", m_, (rq, gt_)); del m_
        m_, rq, gt_ = swap_within_layer(eff, R, a.phi, prot, gens); go(f"swapP{seed}", m_, (rq, gt_)); del m_
        rows, cols = R.nonzero(as_tuple=True); valid = torch.stack([rows, cols], 1); torch.manual_seed(seed * 1_000_000 + idx)
        rnd = [precompute_random_block_attention_masks(n, 1, valid_indices=valid, N=base - round(base * frac), dtype=model.dtype, device=dev) for _ in range(L)]
        rec["kept_pct"][f"random{seed}"] = 100 * sum(int((x[0, 0] == 0).sum()) for x in rnd) / (base * L)
        rec["cond"][f"random{seed}"] = run(inputs, [x[0, 0] == 0 for x in rnd], letters, gt); del rnd, rows, cols, valid
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {k+1}/{len(indices)} done", flush=True)
fo.close(); print("done", time.time() - t0)
