"""STAGE 1 of the open-ended accuracy evaluation (plan: experiments/2026-12-28_open_ended_accuracy_plan.md).
Free greedy generation (no options in the prompt; official eval_mvbench_open_ended conversation + the dataset's forced answer prefix), then rule-based matching
(open_ended_match.py). Conditions: normal, black (all-black frames = no-video control), rev (frame-reversed). Output: raw generations + labels (local only)."""
import sys, os, json, argparse, time, hashlib, subprocess
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from open_ended_match import classify, prep
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--tasks", default="Action Antonym,Action Sequence,Scene Transition,Moving Direction,Object Count")
ap.add_argument("--n", type=int, default=0, help="per task, smoke only"); ap.add_argument("--max_new", type=int, default=12); ap.add_argument("--resume", action="store_true")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out}")
import torch
from PIL import Image
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
model, processor, ds = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench_open_ended", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
tok = processor.tokenizer; tasks = a.tasks.split(",")
items = []; seen = set()
for i, e in enumerate(ds.data_list):
    k = (e["task_type"], e["data"]["video"])
    if e["task_type"] in tasks and k not in seen: seen.add(k); items.append((e["task_type"], e["data"]["video"], i))
if a.n: items = [x for t in tasks for x in [y for y in items if y[0] == t][:a.n]]
meta = {"script": "flow_oe_gen.py", "script_sha256": sha(os.path.abspath(__file__)), "match_sha256": sha(os.path.join(HERE, "open_ended_match.py")), "max_new": a.max_new, "tasks": tasks, "n": len(items),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "plan": "experiments/2026-12-28_open_ended_accuracy_plan.md", "model_config_sha256": sha(os.path.join(a.model_path, "config.json"))}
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
def gen(ex, frames):
    conv = conv_templates["eval_mvbench_open_ended"].copy(); conv.user_query(ex["question"], None, None, is_mm=True); conv.assistant_response(ex["answer_prompt"])
    x = processor(text=conv.get_prompt(), images=frames, return_tensors="pt").to(model.device); x["media_type"] = "video"; torch.cuda.empty_cache()
    out = model.generate(**x, do_sample=False, max_new_tokens=a.max_new, num_beams=1)
    return tok.decode(out[0, x["input_ids"].shape[1]:] if out.shape[1] > x["input_ids"].shape[1] else out[0], skip_special_tokens=True)
t0 = time.time()
for n_, (task, vid, i) in enumerate(items):
    if n_ % 4 == 0: drop()
    if (task, vid) in done: continue
    ex = ds[i]; frames = ex["video_pils"]; d = ds.data_list[i]["data"]
    cands = [c for c in ex["candidates"]]; gold = ex["answer"]; assert gold in cands, (task, gold, cands); gi = cands.index(gold)
    rec = {"task": task, "video": vid, "n_cands": len(cands), "gold_idx": gi}
    for name, fr in (("normal", frames), ("black", [Image.new("RGB", f.size) for f in frames]), ("rev", frames[::-1])):
        g = gen(ex, fr); lab, idx, sc = classify(g, cands, gi); rec[name] = {"gen": g, "label": lab, "idx": idx, "scores": sc}
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {n_+1}/{len(items)} {task} done", flush=True)
fo.close(); print("done", time.time() - t0)
