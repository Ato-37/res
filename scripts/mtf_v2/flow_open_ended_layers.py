"""Free-form layer x path map in the style of Map the Flow (relative probability change of the model's own first token
under a 9-layer attention-knockout window; App. B.1 / §2.2). Paths: v2q, q2l, v2l, r2l (answer-prefix -> last), v2r (video -> answer-prefix rows).
Purpose: find which path/layers move the free-form endpoint before any head-level work (positive-control screen). dev only.
Usage: flow_open_ended_layers.py --out OUT.jsonl --n 20 [--part dev]"""
import sys, os, json, argparse, time, hashlib
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
ap.add_argument("--part", choices=["dev"], default="dev"); ap.add_argument("--skip_n", type=int, default=30); ap.add_argument("--n", type=int, default=20)
ap.add_argument("--format", choices=["ff", "mc"], default="ff"); ap.add_argument("--window", type=int, default=9); ap.add_argument("--starts", default="0,3,6,9,12,15,18,21,23")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
if os.path.exists(a.out): raise SystemExit("exists")
PINNED_SPLIT = "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if sha(a.split) != PINNED_SPLIT: raise SystemExit("split sha mismatch")
import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range
from head_mask import install
split = json.load(open(a.split)); pooling = (8, 12, 12)
model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False, weight_dir=a.model_path,
    dataset_name="tvbench_open_ended" if a.format == "ff" else "tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=pooling, force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); _h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
target = model.language_model.model; tok = processor.tokenizer; L = model.config.text_config.num_hidden_layers
idx = [i for i, e in enumerate(dataset.data_list) if e["task_type"] == "Action Antonym"]
vids = split["tasks"]["Action Antonym"][a.part][a.skip_n:][:a.n]; starts = [int(x) for x in a.starts.split(",")]
meta = {"script": "flow_open_ended_layers.py", "part": a.part, "skip_n": a.skip_n, "n": a.n, "window": a.window, "starts": starts, "split_sha256": sha(a.split), "readout": "fp32_lm_head",
        "model_config_sha256": sha(os.path.join(a.model_path, "config.json")), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "conv": "eval_mvbench_open_ended" if a.format == "ff" else "eval_mvbench", "format": a.format, "cohort": vids,
        "note": "window = layers [s, s+window); path rows/keys defined per path; metric dev = log p_block(a) - log p_normal(a), a = normal top-1 first token"}
fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644); fo = os.fdopen(fd, "w"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

@torch.no_grad()
def lp_of(inputs, masks):
    torch.cuda.empty_cache(); undo = install(target.layers, masks) if masks else (lambda: None)
    try: o = model(**inputs, use_cache=False)
    finally: undo()
    return torch.log_softmax(o.logits[0, -1].float(), 0)

t0 = time.time()
for vid in vids:
    ex = dataset[[i for i in idx if dataset.data_list[i]["data"]["video"] == vid][0]]
    conv = conv_templates["eval_mvbench_open_ended" if a.format == "ff" else "eval_mvbench"].copy()
    if a.format == "ff": conv.user_query(ex["question"], None, None, is_mm=True); conv.assistant_response(ex["answer_prompt"])
    else: conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == model.config.image_token_index)[0].item(); nvis = 1152; n = ids.shape[0] + nvis - 1; last = n - 1
    s, e = find_token_range(tok, ids, ex["question"]); q = [x + nvis - 1 for x in range(s, e)]; vis = list(range(ph, ph + nvis)); pre = list(range(q[-1] + 1, last))
    assert q[0] >= ph + nvis and len(pre) > 0
    rk = {"v2q": ([q], [vis]), "q2l": ([[last]], [q]), "v2l": ([[last]], [vis]), "r2l": ([[last]], [pre]), "v2r": ([pre], [vis])}
    base = lp_of(inputs, None); tgt = int(base.argmax()); rec = {"video": vid, "tgt": tgt, "tgt_text": tok.decode([tgt]), "p_normal": float(base[tgt].exp()), "n_question": len(q), "n_prefix": len(pre), "d": {}}
    for path, (rows, keys) in rk.items():
        m = precompute_attention_masks(n, 1, rows, keys, model.dtype, model.device)
        for st in starts:
            lp = lp_of(inputs, {l: m for l in range(st, min(L, st + a.window))}); rec["d"][f"{path}@{st}"] = float(lp[tgt] - base[tgt])
    fo.write(json.dumps(rec) + "\n"); fo.flush(); print(f"[{time.time()-t0:.0f}s] {vid} {rec['tgt_text']!r} p={rec['p_normal']:.2f}", flush=True)
fo.close(); print("done")
