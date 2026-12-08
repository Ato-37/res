"""Freeze the attention-high control for the free-form video->last head set (outcome-free; same rule as make_attention_control.py):
same layers and counts as the top 10, non-top heads with the largest mean attention from the last position to the video tokens,
free-form prompt, Action Antonym dev videos outside the 30-video selection cohort.
Usage: make_v2l_control.py --out results/open_ended_v2l_sets_20261208.json [--n 0]"""
import sys, os, json, argparse, hashlib, functools
from collections import Counter
sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--select", default=os.path.join(HERE, "..", "..", "results", "open_ended_v2l_heads_20261208.json"))
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(a.out): raise SystemExit("exists")
import torch
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
split_path = os.path.join(HERE, "tvbench_split_v1.json"); split = json.load(open(split_path))
vids = split["tasks"]["Action Antonym"]["dev"][30:]
if a.n: vids = vids[:a.n]
top = [tuple(x) for x in json.load(open(a.select))["v2l:Action Antonym"]["top"]]; count = Counter(l for l, _ in top)
model, processor, ds = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path, num_frames=8, use_lora=False, weight_dir=a.model_path,
    dataset_name="tvbench_open_ended", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8, 12, 12), force_eager=True)
layers = model.language_model.model.layers; H = model.config.text_config.num_attention_heads
idx = {ds.data_list[i]["data"]["video"]: i for i in reversed(range(len(ds.data_list))) if ds.data_list[i]["task_type"] == "Action Antonym"}
store = {}; span = [None, None]
def wrap(fn, l):
    @functools.wraps(fn)
    def w(*args, **kw):
        kw["output_attentions"] = True
        out = fn(*args, **kw); store[l] = out[1][0][:, -1, span[0]:span[1]].float().sum(-1).cpu()
        return (out[0], None, out[2])
    return w
for l in count: layers[l].self_attn.forward = wrap(layers[l].self_attn.forward, l)
total = {l: torch.zeros(H, dtype=torch.float64) for l in count}
for k, vid in enumerate(vids):
    ex = ds[idx[vid]]
    conv = conv_templates["eval_mvbench_open_ended"].copy(); conv.user_query(ex["question"], None, None, is_mm=True); conv.assistant_response(ex["answer_prompt"])
    inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ph = torch.where(inputs["input_ids"][0] == model.config.image_token_index)[0].item(); span[0], span[1] = ph, ph + 1152
    torch.cuda.empty_cache()
    with torch.no_grad(): model(**inputs, use_cache=False)
    for l in count: total[l] += store[l].double()
    if k % 20 == 0: print(f"{k+1}/{len(vids)}", flush=True)
mass = {(l, h): float(total[l][h]) / len(vids) for l in count for h in range(H)}
control = []
for l, c in sorted(count.items()):
    control += sorted((x for x in mass if x[0] == l and x not in top), key=lambda x: (-mass[x], x[1]))[:c]
res = {"v2l": {"pair": "v2l:Action Antonym", "top": [list(x) for x in top], "control": [list(x) for x in control], "n_attention_videos": len(vids),
       "top_mean_mass": sum(mass[x] for x in top) / 10, "control_mean_mass": sum(mass[x] for x in control) / 10,
       "select_sha256": sha(a.select), "split_sha256": sha(split_path)}}
json.dump(res, open(a.out, "x"), indent=1); print(json.dumps(res["v2l"]))
