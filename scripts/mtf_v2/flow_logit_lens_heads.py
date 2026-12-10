"""Direct-readout Logit Lens of every question->last head (layers 15-24, 320 heads), exploratory, no intervention.
Per video: one normal forward pass; for each head (l,h) the head's contribution to the residual at the answer-start position
(head output @ W_O slice) is read through the final RMSNorm (scaled by the real final residual RMS) and lm_head (fp32).
Score = (mean logit of the bag's first-token ids - mean vocab logit) / std of vocab logits, for two bags:
  temporal: fixed order words (TEMPORAL_WORDS, frozen below), option: content words of the video's own options (base-rate control).
Plan/limits: experiments/2026-12-10_logit_lens_top10_heads_plan.md. Differs from the paper's Logit Lens (video-token positions, top-1 share): this is
a head-output readout (new, exploratory). Output: jsonl with a meta header; refuses to overwrite.
"""
import sys, os, json, argparse, re, hashlib, time
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
import torch
TEMPORAL_WORDS = ["before", "after", "first", "then", "next", "finally", "begin", "beginning", "start", "end", "previous", "later", "earlier", "second", "third", "last", "initially", "afterwards", "following", "until"]
STOP = set("a an the of to in on at and or is are was were be being by with for from it its this that as into up down out off person man woman people someone something".split())
LAYERS = range(15, 25)
# Added 2026-12-10 after the first run (user request): paper's Table D "temporal" (action) words, and general action words (POST-HOC: chosen after seeing head 16,3's tokens).
PAPER_ACTION_WORDS = ["close", "down", "drink", "eat", "hold", "on", "open", "put", "sit", "take", "throw", "tidy", "up"]
GENERIC_ACTION_WORDS = ["action", "actions", "activity", "activities", "motion", "movement", "movements", "move", "moving", "moves", "doing"]

def head_contrib(x_last, W_O, H, d):
    """x_last [H*d] (o_proj input at one position), W_O [D, H*d] -> [H, D] per-head contributions (sum over heads == o_proj(x))."""
    return torch.einsum("hk,dhk->hd", x_last.view(H, d), W_O.view(W_O.shape[0], H, d))

def lens_scores(contrib, final_rms, norm_w, lm_w, bag_ids):
    """contrib [H, D] -> score [H] = (mean bag logit - mean vocab logit)/std vocab logit."""
    v = contrib / final_rms * norm_w
    logits = v @ lm_w.T                     # [H, V]
    mu, sd = logits.mean(1), logits.std(1)
    return ((logits[:, bag_ids].mean(1) - mu) / sd), logits

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--split", required=True); ap.add_argument("--part", choices=["dev", "test"], default="test")
    ap.add_argument("--task", required=True); ap.add_argument("--skip_n", type=int, default=0); ap.add_argument("--n_per_task", type=int, default=0)
    ap.add_argument("--select", required=True)
    ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
    a = ap.parse_args()
    if os.path.exists(a.out): raise SystemExit(f"exists {a.out}")
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert sha(a.split) == "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d", "split mismatch"
    assert sha(a.select) == "807be063b8fe26f387079d8e8e5b10cbe9609debf14d0383459673484b00f2c3", "selection mismatch"
    top = [tuple(h) for h in json.load(open(a.select))["q2l:Action Antonym"]["top"]]
    from collections import defaultdict
    from tasks.eval.eval_utils import conv_templates
    from tasks.eval.model_utils import load_model_and_dataset
    from analysis.causal_intervention_tools import find_token_range
    split = json.load(open(a.split))
    model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
        weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
    tok = processor.tokenizer; vocab = tok.get_vocab(); target = model.language_model.model
    H = model.config.text_config.num_attention_heads; D = model.config.text_config.hidden_size; d = D // H
    lm_w = model.language_model.lm_head.weight.float() if hasattr(model.language_model, "lm_head") else None
    if lm_w is None:
        lm_w = next(m for n, m in model.named_modules() if n.endswith("lm_head")).weight.float()
    norm_w = target.norm.weight.float()
    first_id = lambda w: tok(w, add_special_tokens=False)["input_ids"][0]
    temporal_ids = sorted({first_id(w) for w in TEMPORAL_WORDS})
    idx_by = defaultdict(list)
    for i, e in enumerate(dataset.data_list): idx_by[e["task_type"]].append(i)
    cap = {}
    hooks = [target.norm.register_forward_pre_hook(lambda m, args: cap.__setitem__("final", args[0][0, -1].detach().float()))]
    for l in LAYERS:
        hooks.append(target.layers[l].self_attn.o_proj.register_forward_pre_hook(lambda m, args, l=l: cap.__setitem__(l, args[0][0, -1].detach().float())))
    W_O = {l: target.layers[l].self_attn.o_proj.weight.float() for l in LAYERS}
    vids = split["tasks"][a.task][a.part][a.skip_n:]
    if a.n_per_task: vids = vids[:a.n_per_task]
    meta = {"script": "flow_logit_lens_heads.py", "task": a.task, "part": a.part, "skip_n": a.skip_n, "n_per_task": a.n_per_task, "top": top, "temporal_words": TEMPORAL_WORDS,
            "temporal_ids": temporal_ids, "layers": list(LAYERS), "split_sha256": sha(a.split), "model_id": "LLaVA-NeXT-7B-Video-FT", "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "readout": "head output @ W_O -> final RMSNorm (real final-residual RMS) -> lm_head fp32; score=(mean bag logit-mean vocab logit)/std vocab logit"}
    fo = open(a.out, "x", encoding="utf-8"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()
    t0 = time.time()
    for i, vid in enumerate(vids):
        qi = [j for j in idx_by[a.task] if dataset.data_list[j]["data"]["video"] == vid]
        assert qi, f"missing video {vid}"
        ex = dataset[qi[0]]
        conv = conv_templates["eval_mvbench"].copy(); conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
        prompt = conv.get_prompt()
        inputs = processor(text=prompt, images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
        torch.cuda.empty_cache()
        with torch.no_grad(): out = model(**inputs, use_cache=False)
        letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]
        lp = torch.log_softmax(out.logits[0, -1].float(), 0)[[vocab[L] for L in letters]]
        g = letters.index(gt); margin = (lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max()).item()
        opts = re.findall(r"\(([A-D])\) (.+)", prompt)
        words = {w for _, t in opts for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP and len(w) > 2}
        option_ids = sorted({first_id(w) for w in words})
        rms = cap["final"].pow(2).mean().sqrt()
        rec = {"video": vid, "margin": margin, "n_option_ids": len(option_ids), "temporal": {}, "option": {}, "top20": {}, "action_paper": {}, "action_generic": {}, "best_rank": {}}
        bags = {"temporal": temporal_ids, "option": option_ids, "action_paper": sorted({first_id(w) for w in PAPER_ACTION_WORDS}), "action_generic": sorted({first_id(w) for w in GENERIC_ACTION_WORDS})}
        for l in LAYERS:
            c = head_contrib(cap[l], W_O[l], H, d)
            st, logits = lens_scores(c, rms, norm_w, lm_w, temporal_ids)
            so, _ = lens_scores(c, rms, norm_w, lm_w, option_ids)
            for b in ("action_paper", "action_generic"):
                sb, _ = lens_scores(c, rms, norm_w, lm_w, bags[b])
                for h in range(H): rec[b][f"{l},{h}"] = round(float(sb[h]), 4)
            for b, ids_ in bags.items():  # best (1 = top) rank of any bag token in each head's readout
                br = (logits > logits[:, ids_].max(1, keepdim=True).values).sum(1) + 1  # rank of the best bag token
                for h in range(H): rec["best_rank"].setdefault(b, {})[f"{l},{h}"] = int(br[h])
            for h in range(H):
                rec["temporal"][f"{l},{h}"] = round(float(st[h]), 4); rec["option"][f"{l},{h}"] = round(float(so[h]), 4)
                if (l, h) in top: rec["top20"][f"{l},{h}"] = [tok.decode([t]) for t in logits[h].topk(20).indices.tolist()]
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
        if i % 10 == 0: print(f"[{time.time()-t0:.0f}s] {a.task} {i+1}/{len(vids)}", flush=True)
    print("done", time.time() - t0)
