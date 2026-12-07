"""Free-form head search (selection cohort only): block video->last (v2l) on layers 9-23 in all heads, restore exactly one (layer, head), every head once.
Endpoint (Map the Flow App. B.1 style, gold-free): lpt = log p(model's own normal top-1 first token); d = lpt(intervention) - lpt(normal).
Record: d (restore one), d_full (all blocked), both relative to normal. Selection score as in select_loo.py (positive = restoring the head reduces the block effect).
Cohort: first 30 dev videos of Action Antonym (the same head-selection cohort used for the multiple-choice search). Usage: flow_open_ended_loo.py --out OUT.jsonl [--n 30] [--max_heads K] [--done_from A,B]"""
import sys, os, json, argparse, time, hashlib
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from open_ended_io import RANGES
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
ap.add_argument("--path", default="v2l", choices=["v2l"]); ap.add_argument("--n", type=int, default=30); ap.add_argument("--max_heads", type=int, default=0); ap.add_argument("--done_from", default="")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
PINNED_SPLIT = "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out): raise SystemExit("exists")
if sha(a.split) != PINNED_SPLIT: raise SystemExit("split sha mismatch")
import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks
from head_mask import install
split = json.load(open(a.split)); vids = split["tasks"]["Action Antonym"]["dev"][:a.n]   # selection cohort = first 30 dev videos (never used for dev/test evaluation)
assert a.n <= 30
model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False, weight_dir=a.model_path,
    dataset_name="tvbench_open_ended", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); _h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
H = model.config.text_config.num_attention_heads; target = model.language_model.model; layers = list(RANGES[a.path])
idx = [i for i, e in enumerate(dataset.data_list) if e["task_type"] == "Action Antonym"]
meta = {"script": "flow_open_ended_loo.py", "path": a.path, "layers": [layers[0], layers[-1]], "n": a.n, "split_sha256": sha(a.split), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")),
        "readout": "fp32_lm_head", "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "conv": "eval_mvbench_open_ended", "cohort": vids, "H": H}
done = set()
for f in [x for x in a.done_from.split(",") if x]:
    for line in open(f):
        try: r = json.loads(line)
        except ValueError: continue
        if "layer" in r: done.add((r["video"], r["layer"], r["head"]))
fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644); fo = os.fdopen(fd, "w"); fo.write(json.dumps({"meta": meta}) + "\n"); fo.flush()

@torch.no_grad()
def lp_of(inputs, masks):
    torch.cuda.empty_cache(); undo = install(target.layers, masks) if masks else (lambda: None)
    try: o = model(**inputs, use_cache=False)
    finally: undo()
    return torch.log_softmax(o.logits[0, -1].float(), 0)

t0 = time.time()
for vi, vid in enumerate(vids):
    todo = [(l, h) for l in layers for h in range(H) if (vid, l, h) not in done]
    if a.max_heads: todo = todo[:a.max_heads]
    if not todo: continue
    ex = dataset[[i for i in idx if dataset.data_list[i]["data"]["video"] == vid][0]]
    conv = conv_templates["eval_mvbench_open_ended"].copy(); conv.user_query(ex["question"], None, None, is_mm=True); conv.assistant_response(ex["answer_prompt"])
    inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == model.config.image_token_index)[0].item(); nvis = 1152; n = ids.shape[0] + nvis - 1; last = n - 1
    blk = precompute_attention_masks(n, 1, [[last]], [list(range(ph, ph + nvis))], model.dtype, model.device); causal = precompute_attention_masks(n, 1, [], [], model.dtype, model.device)
    base = lp_of(inputs, None); tgt = int(base.argmax()); lb = float(base[tgt])
    dfull = float(lp_of(inputs, {l: blk for l in layers})[tgt]) - lb
    one = blk.expand(1, H, n, n).clone()
    for l, h in todo:
        one[:, h] = causal[:, 0]; masks = {x: blk for x in layers}; masks[l] = one
        d = float(lp_of(inputs, masks)[tgt]) - lb; one[:, h] = blk[:, 0]
        fo.write(json.dumps({"path": a.path, "task": "Action Antonym", "video": vid, "layer": l, "head": h, "d": d, "d_full": dfull, "tgt": tgt, "p_normal": float(base[tgt].exp())}) + "\n"); fo.flush()
    del one; fo.flush(); print(f"[{time.time()-t0:.0f}s] {vi+1}/{len(vids)} {vid} tgt={tok if False else tgt} d_full {dfull:+.3f} p={float(base[tgt].exp()):.2f}", flush=True)
fo.close(); print("done")
