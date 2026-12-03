"""Local exploratory v2q interactions among the four previously top-ranked heads."""
import argparse
import hashlib
import itertools
import json
import os
import re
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
if args.reps != 1:
    parser.error("pair pilot uses one forward per condition and option order")
task = "Action Antonym"
split_path = REPO / "scripts/mtf_v2/tvbench_split_v1.json"
selection_path = EXT / "mtf_v2/outputs/loo_select_AA_v2q_20261129.json"
path = str(EXT / "models/LLaVA-NeXT-7B-Video-FT")
pooling = (8, 12, 12)
layers = range(5, 20)
selection = json.loads(selection_path.read_text())["v2q:Action Antonym"]["top"]
top4 = tuple(tuple(h) for h in selection[:4])
assert top4 == ((12,25),(11,14),(11,26),(11,17))
sets = {"standard": None, "full": ()}
sets.update({f"single{i}": (h,) for i,h in enumerate(top4)})
sets.update({f"pair{i}{j}": (top4[i],top4[j]) for i,j in itertools.combinations(range(4),2)})
conditions = tuple(sets)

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
        "skip": 140 if args.n > 1 else 107, "conditions": conditions,
        "primary": "mean within-video pair interaction across six fixed pairs and two option orders", "top4": top4, "orders": ["original","swap_contents"],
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

    @torch.inference_mode()
    def measure(mode):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        saved = {}
        applied = set()
        if sets[mode] is not None:
            keep = set(sets[mode])
            for layer in layers:
                blocked = [h for h in range(H) if (layer,h) not in keep]
                original = target[layer].self_attn.forward
                saved[layer] = original
                def wrapped(*a, original=original, blocked=blocked, layer=layer, **kw):
                    if kw["position_ids"].size(-1) == kw["attention_mask"].size(-1):
                        applied.add(layer)
                        if len(blocked) == H:
                            kw["attention_mask"] = v2q
                        else:
                            kw["attention_mask"] = layer_mask(causal, v2q, blocked, H)
                    return original(*a, **kw)
                target[layer].self_attn.forward = wrapped
        try:
            result = model(**inputs, use_cache=False)
            if applied != saved.keys():
                raise RuntimeError(f"v2q masks skipped in layers {set(saved) - applied}")
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            lp = result.logits[0, -1, option_ids].float()
            return {"seconds":elapsed, "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                    "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20, "answer":int(lp.argmax()),
                    "margin":float(lp[gold] - lp[1-gold])}
        finally:
            for layer,original in saved.items():
                target[layer].self_attn.forward = original

    for i,video in enumerate(videos):
        if i % 2 == 0:
            clear_file_cache()
        ex = dataset[indices[video]]
        options = ["A","B"]
        option_ids = [vocab[x] for x in options]
        match = re.fullmatch(r"(.*Options:\n)\(A\) ([^\n]*)\n\(B\) ([^\n]*)(\n?)", ex["question"], re.S)
        assert match is not None and len(ex["false_options"]) == 1
        stem, first, second, tail = match.groups()
        row = {"video_number":meta["skip"]+i+1, "orders":{}}
        for swap in (False, True):
            a,b = (second,first) if swap else (first,second)
            gold = options.index(ex["answer"][1]) ^ swap
            prompt = stem + f"(A) {a}\n(B) {b}" + tail
            conv = conv_templates["eval_mvbench"].copy()
            conv.user_query(prompt, None, "\nOnly give the best option.", is_mm=True)
            conv.assistant_response("Best option:(")
            inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device)
            inputs["media_type"] = "video"
            ids = inputs["input_ids"][0]
            (ph,) = torch.where(ids == model.config.image_token_index)[0].tolist()
            nvis = 8 * 144
            n = ids.shape[0]+nvis-1
            left,right = find_token_range(processor.tokenizer,ids,prompt)
            question = list(range(left+nvis-1,right+nvis-1))
            vision = list(range(ph,ph+nvis))
            assert question[0] > vision[-1] and question[-1] < n-1
            causal = precompute_attention_masks(n,1,[],[],model.dtype,model.device)
            v2q = precompute_attention_masks(n,1,[question],[vision],model.dtype,model.device)
            results = {mode: measure(mode)["margin"] for mode in conditions}
            if not all(__import__("math").isfinite(v) for v in results.values()):
                raise RuntimeError(f"Nonfinite margin on row {i+1}")
            if args.n == 1:
                assert abs(measure("pair01")["margin"] - results["pair01"]) <= 0.0001
            row["orders"]["swap_contents" if swap else "original"] = results
            del inputs, causal, v2q
            torch.cuda.empty_cache()
        print(json.dumps(row),file=out,flush=True)
        print(f"{i+1}/{args.n}",flush=True)
