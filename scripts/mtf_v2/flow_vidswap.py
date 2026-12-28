"""VIDEO-SWAP EVALUATION, stage 1 (no intervention). Plan: experiments/2026-12-29_video_swap_plan.md.
S(i, v) = sum log p(gold_i tokens | open-ended prompt of question i [no options], video v), fp32 lm_head. Text fixed, video varied (text and video biases cancel in the 2x2 cross-match).
Per item: own video, black video, reversed video, and K negative videos (gold_j == foil_i; AA/AS) with the cross scores. Output is local only (contains answer text)."""
import sys, os, json, argparse, time, hashlib, subprocess
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vidswap import pick_negatives
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--tasks", default="Action Antonym,Action Sequence,Scene Transition")
ap.add_argument("--n", type=int, default=0, help="per task, smoke only"); ap.add_argument("--K", type=int, default=2); ap.add_argument("--seed", type=int, default=20261229); ap.add_argument("--resume", action="store_true")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out) and not a.resume: raise SystemExit(f"exists {a.out}")
import torch, torch.nn.functional as F
from PIL import Image
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
model, processor, ds = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False,
    weight_dir=a.model_path, dataset_name="tvbench_open_ended", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
_h = next(m for n, m in model.named_modules() if n.endswith("lm_head")); assert _h.bias is None and _h.weight.dtype == torch.bfloat16
_h.forward = lambda x, _w=_h.weight: F.linear(x.float(), _w.float())  # full logits: the model forward always runs its loss branch over all positions
tok = processor.tokenizer; enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]; tasks = a.tasks.split(",")
idx = {}; items = []
for i, e in enumerate(ds.data_list):
    k = (e["task_type"], e["data"]["video"])
    if e["task_type"] in tasks and k not in idx:
        d = e["data"]; gold = d["answer"].lower().strip(); foils = [c.lower().strip() for c in d["candidates"] if c.lower().strip() != gold]
        if e["task_type"] != "Scene Transition": assert len(foils) == 1, (k, gold, foils)  # ST: candidates carry a "from" prefix; no foil is needed (negative = reversed video)
        idx[k] = i; items.append({"task": e["task_type"], "video": d["video"], "gold": gold, "foil": foils[0] if len(foils) == 1 else None})
negs = pick_negatives(items, a.K, a.seed)
if a.n:
    keep = {(t, x["video"]) for t in tasks for x in [y for y in items if y["task"] == t][:a.n]}; run_items = [x for x in items if (x["task"], x["video"]) in keep]
else: run_items = items
meta = {"script": "flow_vidswap.py", "script_sha256": sha(os.path.abspath(__file__)), "helpers_sha256": sha(os.path.join(HERE, "vidswap.py")), "K": a.K, "seed": a.seed, "tasks": tasks, "n": len(run_items),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "model_config_sha256": sha(os.path.join(a.model_path, "config.json")), "plan": "experiments/2026-12-29_video_swap_plan.md", "readout": "fp32_lm_head"}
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
exc = {}
def get_ex(k):
    if k not in exc:
        if len(exc) > 40: exc.clear()
        exc[k] = ds[idx[k]]
    return exc[k]
cache = {}
@torch.no_grad()
def S(text_k, frames, vtag):
    """sum log p(gold text of item text_k | prompt of text_k, frames)."""
    ck = (text_k, vtag)
    if ck in cache: return cache[ck]
    ex = get_ex(text_k); gold = GOLD[text_k]
    conv = conv_templates["eval_mvbench_open_ended"].copy(); conv.user_query(ex["question"], None, None, is_mm=True); conv.assistant_response(ex["answer_prompt"])
    prompt = conv.get_prompt(); base = enc(prompt); full = enc(prompt + " " + gold)
    assert full[:len(base)] == base and len(full) > len(base); gids = full[len(base):]
    x = processor(text=prompt + " " + gold, images=frames, return_tensors="pt").to(model.device); x["media_type"] = "video"; x.pop("labels", None)
    assert x["input_ids"][0, -len(gids):].tolist() == gids, "tokenization mismatch"
    torch.cuda.empty_cache()
    lg = model(**x, use_cache=False).logits[0, -(len(gids) + 1):].float(); lp = torch.log_softmax(lg[:-1], -1)
    s = float(lp[torch.arange(len(gids)), torch.tensor(gids, device=lp.device)].sum()); cache[ck] = s; return s
GOLD = {(x["task"], x["video"]): x["gold"] for x in items}
t0 = time.time()
for n_, it in enumerate(run_items):
    k = (it["task"], it["video"])
    if k in done: continue
    if n_ % 10 == 0: drop()
    fr = get_ex(k)["video_pils"]
    rec = {"task": it["task"], "video": it["video"], "s_ii": S(k, fr, k), "s_black": S(k, [Image.new("RGB", f.size) for f in fr], "black"), "s_rev": S(k, fr[::-1], "rev"), "negs": []}
    for jv in negs[k]:
        kj = (it["task"], jv); frj = get_ex(kj)["video_pils"]; fr = get_ex(k)["video_pils"]
        rec["negs"].append({"j": jv, "s_ij": S(k, frj, kj), "s_jj": S(kj, frj, kj), "s_ji": S(kj, fr, k)})
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print(f"[{time.time()-t0:.0f}s] {n_+1}/{len(run_items)} {it['task']} done", flush=True)
fo.close(); print("done", time.time() - t0)
