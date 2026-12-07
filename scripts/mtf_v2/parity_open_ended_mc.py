"""Parity check: the head-mask construction used by flow_open_ended.py (open_ended_io + masks_for logic) must reproduce
the stored multiple-choice dev results of flow_head_char.py (hc_knock_AA_q2l_20261130.jsonl) when run on the MC prompt.
Usage: parity_open_ended_mc.py --ref REF.jsonl --n 3 --out OUT.json"""
import sys, os, json, argparse
sys.path.insert(0, os.path.expanduser("~/external/map-the-flow-fast")); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--ref", required=True); ap.add_argument("--n", type=int, default=3); ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out): raise SystemExit("exists")
import torch, torch.nn.functional as F
from open_ended_io import RANGES, restore_set, by_layer
from head_mask import install
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range
ref = [json.loads(l) for l in open(a.ref)]; meta = ref[0]["meta"]; rows = ref[1:1 + a.n]
top = [tuple(x) for x in meta["top"]]; lm0 = [tuple(x) for x in meta["lm_sets"][0]]
mp = os.path.expanduser("~/external/models/LLaVA-NeXT-7B-Video-FT")
model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=mp, num_frames=8, use_lora=False, weight_dir=mp, dataset_name="tvbench",
    lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); _h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
H = model.config.text_config.num_attention_heads; target = model.language_model.model; vocab = processor.tokenizer.get_vocab()
universe = [(l, h) for l in RANGES["q2l"] for h in range(H)]; out = []
for r in rows:
    ex = dataset[[i for i, e in enumerate(dataset.data_list) if e["data"]["video"] == r["video"] and e["task_type"] == "Action Antonym"][0]]
    letters = list("AB"); gt = ex["answer"][1]
    conv = conv_templates["eval_mvbench"].copy(); conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    inp = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device); inp["media_type"] = "video"
    ids = inp["input_ids"][0]; ph = torch.where(ids == model.config.image_token_index)[0].item(); nvis = 1152; n = ids.shape[0] + nvis - 1; last = n - 1
    s, e = find_token_range(processor.tokenizer, ids, ex["question"]); q = [x + nvis - 1 for x in range(s, e)]
    blk = precompute_attention_masks(n, 1, [[last]], [q], model.dtype, model.device); causal = precompute_attention_masks(n, 1, [], [], model.dtype, model.device)
    @torch.no_grad()
    def run(blocked):
        torch.cuda.empty_cache(); masks = {}
        for l, hs in by_layer(blocked or []).items():
            if len(hs) == H: masks[l] = blk
            else: m = causal.expand(1, H, n, n).clone(); m[:, hs] = blk; masks[l] = m
        undo = install(target.layers, masks) if masks else (lambda: None)
        try: o = model(**inp, use_cache=False)
        finally: undo()
        lp = torch.log_softmax(o.logits[0, -1].float(), 0)[[vocab[x] for x in letters]]; g = letters.index(gt); del o, masks
        return float(lp[g] - lp[1 - g])
    mb = run(None); rec = {"video": r["video"], "mb": mb, "ref_mb": r["base_margin"]}
    for name, blocked in (("full", universe), ("restore_top10", restore_set(universe, top)), ("restore_lm0", restore_set(universe, lm0))):
        m = run(blocked); rec[name] = {"margin": m, "dev": m - mb, "ref_d": r["d"][name]}
    out.append(rec); print(json.dumps(rec), flush=True)
json.dump(out, open(a.out, "w"), indent=1)
