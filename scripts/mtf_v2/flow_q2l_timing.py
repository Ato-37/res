"""Local dev benchmark for the existing dense q2l mask intervention."""
import argparse
import hashlib
import itertools
import json
import os
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from q2l_timing_resume import inspect_source, remaining_indices, same_json_metadata

import torch
from torch.nn import functional as F

ROOT = Path.home()
REPO = ROOT / "res_mtf_local"
EXT = ROOT / "external"
sys.path[:0] = [str(REPO / "scripts/mtf_v2"), str(EXT / "map-the-flow-fast")]
from head_mask import install, layer_mask
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import find_token_range, precompute_attention_masks

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--n", type=int, required=True)
parser.add_argument("--reps", type=int, required=True)
parser.add_argument("--skip", type=int, default=None, help="dev position of the first video")
parser.add_argument("--resume-from", type=Path, default=None,
                    help="validated interrupted JSONL; write resumed rows to a new --out shard")
args = parser.parse_args()
task = "Action Antonym"
split_path = REPO / "scripts/mtf_v2/tvbench_split_v1.json"
selection_path = EXT / "mtf_v2/outputs/loo_select_AA_q2l_20261129.json"
path = str(EXT / "models/LLaVA-NeXT-7B-Video-FT")
pooling = (8, 12, 12)
conditions = ("standard", "noop_mask", "restore10", "restore5_m1")
layers = range(15, 25)
m1 = {(20,28),(19,4),(18,30),(18,10),(20,10)}
top10 = set(map(tuple, json.loads(selection_path.read_text())["q2l:Action Antonym"]["top"]))
assert len(top10) == 10 and m1 <= top10

resume_info = None
resume_indices = None
resume_source_sha256 = None
if args.resume_from is not None:
    resume_info = inspect_source(
        args.resume_from,
        split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
        selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),
    )
    source_meta, source_rows, _ = resume_info
    expected_skip = args.skip if args.skip is not None else (108 if args.n > 1 else 107)
    if args.n != source_meta["n"] or expected_skip != source_meta["skip"]:
        raise ValueError("--n/--skip must match interrupted run metadata")
    if args.reps != source_meta["reps"]:
        raise ValueError("--reps must match interrupted run metadata")
    resume_indices = remaining_indices(source_meta, source_rows)
    resume_source_sha256 = hashlib.sha256(args.resume_from.read_bytes()).hexdigest()

def clear_file_cache():
    subprocess.run([sys.executable, str(EXT / "mtf_v2/scripts/drop_cache_user.py")], check=True)
    fields = dict((s.split()[0][:-1], int(s.split()[1])) for s in Path("/proc/meminfo").read_text().splitlines())
    print("available GiB", round(fields["MemAvailable"] / 2**20, 2), flush=True)
    if fields["MemAvailable"] < 2 * 2**20:
        raise RuntimeError("Host MemAvailable is below 2 GiB")

with args.out.open("x") as out:
    meta = {
        "n": args.n, "reps": args.reps, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "model": "LLaVA-NeXT-7B-Video-FT", "frames": 8, "pooling": pooling,
        "mode": "eager, use_cache=False, fp32 lm_head", "seed": 0,
        "skip": args.skip if args.skip is not None else (108 if args.n > 1 else 107), "conditions": conditions,
        "timing": "wall clock with CUDA synchronization; forward and dynamic mask construction",
    }
    if resume_info is not None:
        if not same_json_metadata(resume_info[0], meta):
            raise RuntimeError("interrupted metadata differs from current runtime/configuration")
        meta.update({"resume_from_sha256": resume_source_sha256,
                     "resume_from_rows": len(resume_info[1]),
                     "resume_start_index": resume_indices[0] if resume_indices else args.n})
    print(json.dumps({"meta":meta}), file=out, flush=True)
    clear_file_cache()
    model, processor, dataset = load_model_and_dataset(
        rank=0, world_size=1, pretrained_model_name_or_path=path, num_frames=8,
        use_lora=False, weight_dir=path, dataset_name="tvbench", lora_alpha=0,
        lora_target_modules=["q_proj","v_proj"], pooling_shape=pooling, force_eager=True)
    model.eval()
    head = next(m for n,m in model.named_modules() if n.endswith("lm_head"))
    assert head.bias is None and head.weight.dtype == torch.bfloat16
    head.forward = lambda hidden: F.linear(hidden.float(), head.weight.float())
    target = model.language_model.model.layers
    H = model.config.text_config.num_attention_heads
    vocab = processor.tokenizer.get_vocab()
    indices = {e["data"]["video"]:i for i,e in reversed(list(enumerate(dataset.data_list))) if e["task_type"] == task}
    split = json.loads(split_path.read_text())
    videos = split["tasks"][task]["dev"][meta["skip"]:meta["skip"]+args.n]
    assert len(videos) == args.n and len(set(videos)) == args.n
    offsets = list(range(4))
    random.Random(0).shuffle(offsets)

    @torch.inference_mode()
    def measure(mode):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        saved = {}
        if mode != "standard":
            keep = top10 if mode == "restore10" else m1 if mode == "restore5_m1" else set()
            for layer in layers:
                blocked = [h for h in range(H) if (layer,h) not in keep]
                original = target[layer].self_attn.forward
                saved[layer] = original
                def wrapped(*a, original=original, blocked=blocked, **kw):
                    if kw["position_ids"].size(-1) == kw["attention_mask"].size(-1):
                        if mode == "noop_mask":
                            kw["attention_mask"] = causal
                        elif len(blocked) == H:
                            kw["attention_mask"] = q2l
                        else:
                            kw["attention_mask"] = layer_mask(causal, q2l, blocked, H)
                    return original(*a, **kw)
                target[layer].self_attn.forward = wrapped
        try:
            result = model(**inputs, use_cache=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            lp = result.logits[0, -1, option_ids].float()
            return {"seconds":elapsed, "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                    "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20, "answer":int(lp.argmax()),
                    "margin":float(lp[gold] - lp[1-gold])}
        finally:
            for layer,original in saved.items():
                target[layer].self_attn.forward = original

    cohort_indices = resume_indices if resume_indices is not None else list(range(len(videos)))
    for i in cohort_indices:
        video = videos[i]
        if i % 2 == 0:
            clear_file_cache()
        ex = dataset[indices[video]]
        options = ["A","B"]
        option_ids = [vocab[x] for x in options]
        gold = options.index(ex["answer"][1])
        conv = conv_templates["eval_mvbench"].copy()
        conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True)
        conv.assistant_response("Best option:(")
        inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device)
        inputs["media_type"] = "video"
        ids = inputs["input_ids"][0]
        nvis = 8*144
        n = ids.shape[0]+nvis-1
        left,right = find_token_range(processor.tokenizer,ids,ex["question"])
        question = list(range(left+nvis-1,right+nvis-1))
        causal = precompute_attention_masks(n,1,[],[],model.dtype,model.device)
        q2l = precompute_attention_masks(n,1,[[n-1]],[question],model.dtype,model.device)
        if i == 0:
            for mode in conditions:
                measure(mode)
        row = {"video_number":meta["skip"]+i+1,"gold":gold,"conditions":defaultdict(list)}
        for rep in range(args.reps):
            rank = offsets[(i+rep)%4]
            for mode in conditions[rank:]+conditions[:rank]:
                row["conditions"][mode].append(measure(mode))
        for a,b in zip(row["conditions"]["standard"],row["conditions"]["noop_mask"]):
            if a["answer"]!=b["answer"] or abs(a["margin"]-b["margin"])>0.0001:
                raise RuntimeError(f"No-op mask failed parity on row {i+1}")
        print(json.dumps(row),file=out,flush=True)
        print(f"{i+1}/{args.n}", {k:round(statistics.median(x["seconds"] for x in v),3) for k,v in row["conditions"].items()},flush=True)
        del inputs, causal, q2l
        torch.cuda.empty_cache()
