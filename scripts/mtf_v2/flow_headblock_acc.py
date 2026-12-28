"""MAP-THE-FLOW-STYLE HEAD KNOCKOUT with ACCURACY as the base metric. Plan: experiments/2026-12-28_head_knockout_accuracy_plan.md.
Blocks last-row -> question-key attention in chosen heads (q2l, layers 15-24 of the official effective pathway) and scores option accuracy over option orders."""
import sys, os, json, argparse, time, hashlib, subprocess, random
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pathway_reg_orders import eval_orders
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--cohort", required=True); ap.add_argument("--sets", required=True)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--tasks", default="Action Sequence,Scene Transition"); ap.add_argument("--nrand", type=int, default=3); ap.add_argument("--resume", action="store_true")
ap.add_argument("--split", default=os.path.join(HERE, "tvbench_split_v1.json"))
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out}")
assert sha(a.split) == "d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d"
import torch, torch.nn.functional as F
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import find_token_range
from headblock_masks import block_last_row, block_last_row_heads
model, processor, ds = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())
layers = model.language_model.model.layers; L = len(layers); vocab = processor.tokenizer.get_vocab(); NH, HD = 32, 128
split = json.load(open(a.split)); TASKS = list(split["tasks"])
IDX = {t: {ds.data_list[i]["data"]["video"]: i for i in reversed(range(len(ds.data_list))) if ds.data_list[i]["task_type"] == t} for t in TASKS}
def examples(task, vid):
    i = IDX[task][vid]; data = ds.data_list[i]["data"]; orig = data["candidates"]; frames = None
    for k, order in enumerate(eval_orders(len(orig))):
        data["candidates"] = [orig[j] for j in order]
        try: ex = ds[i]
        finally: data["candidates"] = orig
        if frames is None: frames = ex["video_pils"]
        yield k, ex, frames
def inputs_for(ex, frames):
    conv = conv_templates["eval_mvbench"].copy(); conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    x = processor(text=conv.get_prompt(), images=frames, return_tensors="pt").to(model.device); x["media_type"] = "video"; return x

image_token_index = model.config.image_token_index; MIN = torch.finfo(model.dtype).min
SETS = json.load(open(a.sets)); TOP = [tuple(x) for x in SETS["q2l"]["top"]]; QL = range(15, 25)
byl = {}
for l, h in TOP: byl.setdefault(l, []).append(h)
COND = {"base": {}, "q2l_all": {l: None for l in QL}, "q2l_top10": {l: hs for l, hs in byl.items()}}
for r in range(a.nrand):   # layer-matched random heads (same number per layer, excluding the top heads), fixed seeds
    rng = random.Random(20261228 + r); COND[f"q2l_rand{r}"] = {l: rng.sample([h for h in range(NH) if (l, h) not in set(TOP)], len(hs)) for l, hs in byl.items()}
cohort = [tuple(x) for x in json.load(open(a.cohort)) if x[0] in a.tasks.split(",")]; cohort = cohort[:a.n] if a.n else cohort
meta = {"script": "flow_headblock_acc.py", "script_sha256": sha(os.path.abspath(__file__)), "masks_sha256": sha(os.path.join(HERE, "headblock_masks.py")), "cohort_sha256": sha(a.cohort), "sets_sha256": sha(a.sets),
        "readout": "fp32_lm_head", "torch": torch.__version__, "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(0), "tasks": a.tasks, "n": len(cohort),
        "conditions": {k: {str(l): v for l, v in c.items()} for k, c in COND.items()}, "plan": "experiments/2026-12-28_head_knockout_accuracy_plan.md"}
drop = lambda: subprocess.run([sys.executable, os.path.expanduser("~/external/mtf_v2/scripts/drop_cache_user.py")], check=True, stdout=subprocess.DEVNULL)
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

@torch.no_grad()
def run(x, spec, qkeys, last):
    """spec: {layer: None (all heads) | head list}. Wraps self_attn.forward of those layers for the first (full) forward only."""
    saved = {}
    def wrap(fn, heads):
        def w(*args, **kw):
            if kw["position_ids"].size(-1) == kw["attention_mask"].size(-1):
                am = kw["attention_mask"]; kw["attention_mask"] = block_last_row(am, None, last, qkeys, MIN) if heads is None else block_last_row_heads(am, NH, heads, last, qkeys, MIN)
            return fn(*args, **kw)
        return w
    for l, hs in spec.items(): saved[l] = layers[l].self_attn.forward; layers[l].self_attn.forward = wrap(saved[l], hs)
    try: lg = model(**x, use_cache=False).logits[0, -1].float()
    finally:
        for l, f in saved.items(): layers[l].self_attn.forward = f
    return lg
t0 = time.time()
for i, (task, vid) in enumerate(cohort):
    if i % 3 == 0: drop()
    if (task, vid) in done: continue
    rec = {"task": task, "video": vid, "orders": []}
    for k, ex, frames in examples(task, vid):
        letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]; ids_ = [vocab[x] for x in letters]; g = letters.index(gt)
        x = inputs_for(ex, frames); ids = x["input_ids"][0]; ph = torch.where(ids == image_token_index)[0].item(); nvis = 8 * 144; n = ids.shape[0] + nvis - 1; last = n - 1
        s, e = find_token_range(processor.tokenizer, ids, ex["question"]); assert s > -1; question = [t + nvis - 1 for t in range(s, e)]; assert question[0] > ph + nvis and question[-1] < last
        row = {"order": k, "gold": g, "n_options": len(letters), "n_question_tokens": len(question)}
        for name, spec in COND.items():
            lp = torch.log_softmax(run(x, spec, question, last), 0)[ids_]
            row[name] = {"pred": int(lp.argmax()), "m": float(lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max())}
        rec["orders"].append(row)
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {i+1}/{len(cohort)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
