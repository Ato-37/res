"""Local dev comparison of removing video tokens after decoder layer 20.

Compare standard/no-op, video-key knockout in layers 21–32, and physical
removal before layer 21 while retaining original RoPE positions. KV cache off.
Only one GPU process may execute this CLI at a time.
"""
import argparse
import functools
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HOME_DIR = Path.home()
REPO = HOME_DIR / "res_mtf_local"
EXTERNAL = HOME_DIR / "external"
CODE = EXTERNAL / "map-the-flow-fast"
sys.path[:0] = [str(CODE), str(REPO / "scripts/mtf_v2")]
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clear_file_cache():
    subprocess.run([sys.executable, str(EXTERNAL / "mtf_v2/scripts/drop_cache_user.py")], check=True)
    mem = {line.split()[0].rstrip(":"): int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()}
    print(f"MemAvailable={mem['MemAvailable']/2**20:.2f} GiB", flush=True)
    if mem["MemAvailable"] < 2 * 2**20:
        raise RuntimeError("MemAvailable below 2 GiB")


def install_intervention(layers, mode, keep, video, n_tokens, first_layer):
    """Wrap decoder layers, preserving original positional indices after pruning."""
    original = {}
    seen = {}
    for index in range(first_layer, len(layers)):
        layer = layers[index]
        saved = layer.forward
        original[index] = saved

        @functools.wraps(saved)
        def forward(hidden_states, *args, saved=saved, index=index, **kwargs):
            if args:
                raise RuntimeError("Unexpected positional decoder arguments")
            if kwargs.get("use_cache") or kwargs.get("past_key_value") is not None:
                raise RuntimeError("Token deletion requires use_cache=False and no past state")
            seen[index] = seen.get(index, 0) + 1
            mask = kwargs.get("attention_mask")
            position_ids = kwargs.get("position_ids")
            if mask is None or mask.ndim != 4 or position_ids is None:
                raise RuntimeError("Expected eager 4D causal mask and explicit positions")
            if mode == "block_video_keys":
                mask = mask.clone()
                mask[..., video] = torch.finfo(mask.dtype).min
                kwargs["attention_mask"] = mask
            elif mode == "drop_video":
                if index == first_layer:
                    if hidden_states.shape[1] != n_tokens:
                        raise RuntimeError("Unexpected sequence length at pruning boundary")
                    hidden_states = hidden_states.index_select(1, keep)
                if hidden_states.shape[1] != keep.numel():
                    raise RuntimeError("Video tokens reappeared after pruning")
                if mask.shape[-2] != n_tokens or mask.shape[-1] < n_tokens:
                    raise RuntimeError("Expected the original full causal mask")
                # LlamaModel passes its original mask and positions to every layer.
                kwargs["attention_mask"] = mask.index_select(-2, keep).index_select(-1, keep)
                kwargs["position_ids"] = position_ids.index_select(-1, keep)
                if kwargs.get("cache_position") is not None:
                    kwargs["cache_position"] = kwargs["cache_position"].index_select(0, keep)
                if "position_embeddings" in kwargs:
                    raise RuntimeError("This runner targets per-layer RoPE, not shared position_embeddings")
            elif mode != "noop":
                raise ValueError(mode)
            return saved(hidden_states, **kwargs)

        layer.forward = forward

    def undo():
        for index, saved in original.items():
            layers[index].forward = saved

    return undo, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true", help="Record a failed gate for diagnosis only; never approve a benchmark")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--skip", type=int, default=108)
    parser.add_argument("--task", default="Action Antonym", choices=["Action Antonym", "Scene Transition"])
    parser.add_argument("--parity-atol", type=float, default=0.05, help="Numerical screening bound on full-vocabulary final logits, not exact equality")
    args = parser.parse_args()
    if args.n < 1 or args.reps < 1:
        parser.error("n and reps must be positive")
    split_path = REPO / "scripts/mtf_v2/tvbench_split_v1.json"
    model_path = EXTERNAL / "models/LLaVA-NeXT-7B-Video-FT"
    conditions = ("standard", "noop", "block_video_keys", "drop_video")
    first_layer = 20
    dev = json.loads(split_path.read_text())["tasks"][args.task]["dev"]
    videos = dev[args.skip:args.skip + args.n]
    if len(videos) != args.n or len(set(videos)) != args.n:
        raise RuntimeError("Requested dev cohort unavailable or duplicated")
    with args.out.open("x") as output:
        clear_file_cache()
        model, processor, dataset = load_model_and_dataset(
            rank=0, world_size=1, pretrained_model_name_or_path=str(model_path),
            num_frames=8, use_lora=False, weight_dir=str(model_path), dataset_name="tvbench",
            lora_alpha=0, lora_target_modules=["q_proj", "v_proj"], pooling_shape=(8,12,12), force_eager=True)
        model.eval()
        layers = model.language_model.model.layers
        if len(layers) != 32:
            raise RuntimeError("Expected 32 decoder layers")
        head = next(module for name,module in model.named_modules() if name.endswith("lm_head"))
        if head.bias is not None or head.weight.dtype != torch.bfloat16:
            raise RuntimeError("Expected unbiased bf16 lm_head")
        head.forward = lambda hidden: F.linear(hidden.float(), head.weight.float())
        vocab = processor.tokenizer.get_vocab()
        indices = {}
        for index, entry in enumerate(dataset.data_list):
            if entry["task_type"] == args.task:
                indices.setdefault(entry["data"]["video"], index)
        metadata = {
            "script":"token_drop_after_layer20", "task":args.task, "part":"dev", "skip":args.skip,
            "n":args.n, "reps":args.reps, "seed":0, "conditions":conditions,
            "first_pruned_layer_zero_based":first_layer, "position_ids":"original retained positions",
            "frames":8, "pooling":[8,12,12], "cache":False, "precision":"bf16 model / fp32 lm_head",
            "torch":torch.__version__, "transformers":__import__("transformers").__version__,
            "cuda":torch.version.cuda, "gpu":torch.cuda.get_device_name(),
            "split_sha256":sha256(split_path), "script_sha256":sha256(Path(__file__)),
            "model_config_sha256":sha256(model_path/"config.json"),
            "model_index_sha256":sha256(model_path/"model.safetensors.index.json"),
            "model_utils_sha256":sha256(CODE/"tasks/eval/model_utils.py"),
            "parity_atol":args.parity_atol, "diagnostic_only":args.diagnose,
            "timing":"CUDA synchronized wall time including hook setup, mask slicing, model forward, and drop-only full-logit scatter for Pllava outer loss compatibility; excludes CUDA empty_cache and data preparation",
        }
        output.write(json.dumps({"meta":metadata})+"\n"); output.flush()

        for row_index, video_id in enumerate(videos):
            clear_file_cache()
            example = dataset[indices[video_id]]
            letters = list("ABCD"[:len(example["false_options"])+1])
            gold = letters.index(example["answer"][1])
            option_ids = [vocab[letter] for letter in letters]
            conv = conv_templates["eval_mvbench"].copy()
            conv.user_query(example["question"],None,"\nOnly give the best option.",is_mm=True)
            conv.assistant_response("Best option:(")
            inputs = processor(text=conv.get_prompt(),images=example["video_pils"],return_tensors="pt").to(model.device)
            inputs["media_type"] = "video"
            ids = inputs["input_ids"][0]
            (start,) = torch.where(ids == model.config.image_token_index)[0].tolist()
            n_tokens = ids.numel()+8*144-1
            video = torch.arange(start,start+8*144,device=model.device)
            keep = torch.cat((torch.arange(start,device=model.device),torch.arange(start+8*144,n_tokens,device=model.device)))
            if keep[-1].item() != n_tokens-1:
                raise RuntimeError("Final answer position was removed")

            @torch.inference_mode()
            def measure(mode):
                torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                start_time = time.perf_counter()
                undo, seen = (lambda:None, {}) if mode == "standard" else install_intervention(layers,mode,keep,video,n_tokens,first_layer)
                diagnostic_states = {}
                handles = []
                if args.diagnose and mode in ("block_video_keys", "drop_video"):
                    for li in range(first_layer, 32):
                        def capture(module, arguments, result, li=li):
                            value = result[0].detach()
                            if value.shape[1] == n_tokens: value = value.index_select(1, keep)
                            diagnostic_states[str(li+1)] = value.float().cpu()
                        handles.append(layers[li].register_forward_hook(capture))
                original_lm_forward = model.language_model.forward
                compact_output_length = n_tokens
                if mode == "drop_video":
                    def restore_outer_shape(*lm_args, **lm_kwargs):
                        nonlocal compact_output_length
                        result = original_lm_forward(*lm_args, **lm_kwargs)
                        compact = result.logits
                        compact_output_length = compact.shape[1]
                        if compact_output_length != keep.numel():
                            raise RuntimeError("Unexpected compact language-model output length")
                        # Pllava's inference wrapper also computes a loss against full-length
                        # auto-generated labels. Restore shape for that wrapper only. These
                        # placeholder video logits are never used as the reported endpoint.
                        full = compact.new_zeros((compact.shape[0], n_tokens, compact.shape[2]))
                        full.index_copy_(1, keep, compact)
                        result.logits = full
                        return result
                    model.language_model.forward = restore_outer_shape
                try:
                    result = model(**inputs,use_cache=False)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter()-start_time
                    if mode != "standard" and seen != dict.fromkeys(range(first_layer,32),1):
                        raise RuntimeError(f"Wrong layer coverage: {seen}")
                    logits = result.logits[0,-1].float().detach().cpu()
                    if not torch.isfinite(logits).all():
                        raise RuntimeError("Non-finite output logits")
                    option_logits = logits[option_ids]
                    foil = torch.cat((option_logits[:gold],option_logits[gold+1:])).max()
                    return {
                        "seconds":seconds,"margin":float(option_logits[gold]-foil),
                        "answer_index":int(option_logits.argmax()),"option_logits":option_logits.tolist(),
                        "output_length":result.logits.shape[1],
                        "decoder_output_length":compact_output_length,
                        "states": diagnostic_states,
                        "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                        "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                    }, logits
                finally:
                    model.language_model.forward = original_lm_forward
                    for handle in handles: handle.remove()
                    undo()

            # Each condition has its own warm-up before measured repetitions.
            for mode in conditions:
                measure(mode)
            row = {"video_number":args.skip+row_index+1,"gold_index":gold,"tokens_before":n_tokens,"tokens_after":keep.numel(),"conditions":{name:[] for name in conditions},"parity":[]}
            for repeat in range(args.reps):
                offset = (row_index+repeat)%4
                order = conditions[offset:]+conditions[:offset]
                logits_by_mode = {}
                for mode in order:
                    measured, logits_by_mode[mode] = measure(mode)
                    row["conditions"][mode].append(measured)
                noop_error = float((logits_by_mode["standard"]-logits_by_mode["noop"]).abs().max())
                block_drop_error = float((logits_by_mode["block_video_keys"]-logits_by_mode["drop_video"]).abs().max())
                block_drop_option_error = float((logits_by_mode["block_video_keys"][option_ids]-logits_by_mode["drop_video"][option_ids]).abs().max())
                parity = {"noop_max_abs_logit_error":noop_error,"block_drop_max_abs_logit_error":block_drop_error,"block_drop_max_abs_option_logit_error":block_drop_option_error}
                if args.diagnose:
                    bs = row["conditions"]["block_video_keys"][-1].pop("states")
                    ds = row["conditions"]["drop_video"][-1].pop("states")
                    row["layer_errors"] = {k: {"max_abs": float((bs[k]-ds[k]).abs().max()), "rms": float((bs[k]-ds[k]).square().mean().sqrt())} for k in bs}
                    for values in row["conditions"].values():
                        for value in values: value.pop("states", None)
                else:
                    for values in row["conditions"].values():
                        for value in values: value.pop("states", None)
                row["parity"].append(parity)
                if noop_error > 1e-4:
                    raise RuntimeError(f"No-op parity failure: {parity}")
                pair = [row["conditions"][name][-1] for name in ("block_video_keys","drop_video")]
                margin_error = abs(pair[0]["margin"] - pair[1]["margin"])
                parity["block_drop_margin_error"] = margin_error
                same_answer = pair[0]["answer_index"] == pair[1]["answer_index"]
                if block_drop_error > args.parity_atol or margin_error > 0.02 or not same_answer:
                    output.write(json.dumps({"failure":"block/drop numerical screening failed","video_number":row["video_number"],"parity":parity})+"\n"); output.flush()
                    if not args.diagnose: raise RuntimeError(f"Block/drop parity exceeds prespecified tolerance: {parity}")
                    row["screening_pass"] = False
                del logits_by_mode
            row["diagnostic_only"] = args.diagnose
            output.write(json.dumps(row)+"\n"); output.flush()
            print(f"{row_index+1}/{args.n}", {name:round(statistics.median(v["seconds"] for v in values),4) for name,values in row["conditions"].items()}, "parity",max(v["block_drop_max_abs_logit_error"] for v in row["parity"]),flush=True)
            del inputs,keep,video
            torch.cuda.empty_cache()
        clear_file_cache()


if __name__ == "__main__":
    main()
