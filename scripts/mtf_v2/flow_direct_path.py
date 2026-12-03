"""Exploratory local 2×2 attention knockout for video→question and video→last."""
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
args = parser.parse_args()
task = "Action Antonym"
split_path = REPO / "scripts/mtf_v2/tvbench_split_v1.json"
path = str(EXT / "models/LLaVA-NeXT-7B-Video-FT")
pooling = (8, 12, 12)
conditions = ("standard", "direct", "question", "joint", "positive")
question_layers = range(5, 20)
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
        "model": "LLaVA-NeXT-7B-Video-FT", "frames": 8, "pooling": pooling,
        "mode": "eager, use_cache=False, fp32 lm_head", "seed": 0,
        "skip": 116 if args.n > 1 else 107, "conditions": conditions,
        "primary": "paired oriented margin interaction: Q - DQ - baseline + D", "positive": "all post-video rows to video at all layers",
    }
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
    offsets = list(range(len(conditions)))
    random.Random(0).shuffle(offsets)

    @torch.inference_mode()
    def measure(mode):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        undo = install(target, masks[mode]) if masks[mode] else lambda: None
        try:
            result = model(**inputs, use_cache=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            lp = result.logits[0, -1, option_ids].float()
            return {"seconds":elapsed, "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                    "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20, "answer":int(lp.argmax()),
                    "margin":float(lp[gold] - lp[1-gold])}
        finally:
            undo()

    for i,video in enumerate(videos):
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
        image_index = model.config.image_token_index
        (ph,) = torch.where(ids == image_index)[0].tolist()
        vision = list(range(ph,ph+nvis))
        assert question[0] > vision[-1] and question[-1] < n-1
        def build(rows):
            return precompute_attention_masks(n,1,[rows],[vision],model.dtype,model.device)
        direct, q, joint, positive = (build(rows) for rows in ([n-1], question, question+[n-1], list(range(ph+nvis,n))))
        all_layers = range(len(target))
        masks = {
            "standard": {},
            "direct": dict.fromkeys(all_layers,direct),
            "question": dict.fromkeys(question_layers,q),
            "joint": {l: joint if l in question_layers else direct for l in all_layers},
            "positive": dict.fromkeys(all_layers,positive),
        }
        if i == 0:
            causal = precompute_attention_masks(n,1,[],[],model.dtype,model.device)
            for actual,rows in ((direct,[n-1]),(q,question),(joint,question+[n-1]),(positive,list(range(ph+nvis,n)))):
                expected = torch.zeros_like(actual, dtype=torch.bool)
                expected[:,:,rows,vision[0]:vision[-1]+1] = True
                assert torch.equal(actual != causal, expected)
                assert (actual == 0).any(-1).all()
            del causal
        row = {"video_number":meta["skip"]+i+1,"gold":gold,"conditions":defaultdict(list)}
        for rep in range(args.reps):
            rank = offsets[(i+rep)%len(conditions)]
            for mode in conditions[rank:]+conditions[:rank]:
                row["conditions"][mode].append(measure(mode))
        for scores in row["conditions"].values():
            if not all(__import__("math").isfinite(x["margin"]) for x in scores):
                raise RuntimeError(f"Nonfinite margin on row {i+1}")
        print(json.dumps(row),file=out,flush=True)
        print(f"{i+1}/{args.n}", {k:round(statistics.median(x["seconds"] for x in v),3) for k,v in row["conditions"].items()},flush=True)
        del inputs, masks, direct, q, joint, positive
        torch.cuda.empty_cache()
