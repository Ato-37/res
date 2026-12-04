"""Standard vs removing video tokens after decoder layer 20, on whole held-out cohorts (answers, margins, time).

Same model, intervention (imported from run_video_token_drop.py), margin definition and timing scope as the 8-video run;
one warm-up and one measured forward per condition per video. Plan: experiments/2026-12-05_token_drop_accuracy_plan.md.
One GPU process at a time.
"""
import argparse, json, time
from pathlib import Path

import torch
import torch.nn.functional as F

from run_video_token_drop import CODE, EXTERNAL, REPO, clear_file_cache, install_intervention, sha256
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset

CONDITIONS = ("standard", "block_video_keys", "drop_video")
FIRST_LAYER = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", required=True, choices=["Action Antonym", "Scene Transition"])
    parser.add_argument("--part", required=True, choices=["dev", "test"])
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--n", type=int, default=0, help="0 = all remaining videos of the part")
    parser.add_argument("--done-from", default="")
    args = parser.parse_args()
    split_path = REPO / "scripts/mtf_v2/tvbench_split_v1.json"
    model_path = EXTERNAL / "models/LLaVA-NeXT-7B-Video-FT"
    videos = json.loads(split_path.read_text())["tasks"][args.task][args.part][args.skip:]
    if args.n:
        videos = videos[:args.n]
    meta = {"script": "flow_token_drop_accuracy", "task": args.task, "part": args.part, "skip": args.skip, "n": len(videos),
            "conditions": list(CONDITIONS), "first_pruned_layer_zero_based": FIRST_LAYER, "frames": 8, "pooling": [8, 12, 12],
            "precision": "bf16 model / fp32 lm_head", "cache": False, "seed": 0,
            "torch": torch.__version__, "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(),
            "split_sha256": sha256(split_path), "model_config_sha256": sha256(model_path / "config.json"),
            "model_index_sha256": sha256(model_path / "model.safetensors.index.json"),
            "model_utils_sha256": sha256(CODE / "tasks/eval/model_utils.py")}
    done = set()
    for name in filter(None, args.done_from.split(",")):
        for line in Path(name).read_text().splitlines():
            record = json.loads(line)
            if "meta" in record:
                different = {k for k in meta if record["meta"].get(k) != meta[k]}
                if different:
                    raise SystemExit(f"resume metadata differs: {different}")
            elif "video" in record:
                done.add(record["video"])
    with args.out.open("x") as output:
        output.write(json.dumps({"meta": dict(meta, script_sha256=sha256(Path(__file__)))}) + "\n")
        output.flush()
        clear_file_cache()
        model, processor, dataset = load_model_and_dataset(
            rank=0, world_size=1, pretrained_model_name_or_path=str(model_path), num_frames=8, use_lora=False,
            weight_dir=str(model_path), dataset_name="tvbench", lora_alpha=0, lora_target_modules=["q_proj", "v_proj"],
            pooling_shape=(8, 12, 12), force_eager=True)
        model.eval()
        layers = model.language_model.model.layers
        head = next(m for n, m in model.named_modules() if n.endswith("lm_head"))
        if len(layers) != 32 or head.bias is not None or head.weight.dtype != torch.bfloat16:
            raise RuntimeError("Unexpected model")
        head.forward = lambda hidden: F.linear(hidden.float(), head.weight.float())
        vocab = processor.tokenizer.get_vocab()
        indices = {}
        for index, entry in enumerate(dataset.data_list):
            if entry["task_type"] == args.task:
                indices.setdefault(entry["data"]["video"], index)
        for row_index, video_id in enumerate(videos):
            if video_id in done:
                continue
            if row_index % 2 == 0:
                clear_file_cache()
            example = dataset[indices[video_id]]
            letters = list("ABCD"[:len(example["false_options"]) + 1])
            gold = letters.index(example["answer"][1])
            option_ids = [vocab[x] for x in letters]
            conv = conv_templates["eval_mvbench"].copy()
            conv.user_query(example["question"], None, "\nOnly give the best option.", is_mm=True)
            conv.assistant_response("Best option:(")
            inputs = processor(text=conv.get_prompt(), images=example["video_pils"], return_tensors="pt").to(model.device)
            inputs["media_type"] = "video"
            ids = inputs["input_ids"][0]
            (start,) = torch.where(ids == model.config.image_token_index)[0].tolist()
            n_tokens = ids.numel() + 8 * 144 - 1
            video = torch.arange(start, start + 8 * 144, device=model.device)
            keep = torch.cat((torch.arange(start, device=model.device), torch.arange(start + 8 * 144, n_tokens, device=model.device)))
            if keep[-1].item() != n_tokens - 1:
                raise RuntimeError("Final answer position was removed")

            @torch.inference_mode()
            def measure(mode):
                torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                begin = time.perf_counter()
                undo, seen = (lambda: None, {}) if mode == "standard" else install_intervention(layers, mode, keep, video, n_tokens, FIRST_LAYER)
                original = model.language_model.forward
                if mode == "drop_video":
                    def restore_outer_shape(*a, **kw):
                        # Same shim as the 8-video run: only the outer loss needs full length; the last position is real.
                        result = original(*a, **kw)
                        compact = result.logits
                        if compact.shape[1] != keep.numel():
                            raise RuntimeError("Unexpected compact output length")
                        full = compact.new_zeros((compact.shape[0], n_tokens, compact.shape[2]))
                        full.index_copy_(1, keep, compact)
                        result.logits = full
                        return result
                    model.language_model.forward = restore_outer_shape
                try:
                    result = model(**inputs, use_cache=False)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - begin
                    if mode != "standard" and seen != dict.fromkeys(range(FIRST_LAYER, 32), 1):
                        raise RuntimeError(f"Wrong layer coverage: {seen}")
                    option_logits = result.logits[0, -1].float()[option_ids].cpu()
                    if not torch.isfinite(option_logits).all():
                        raise RuntimeError("Non-finite output")
                    foil = torch.cat((option_logits[:gold], option_logits[gold + 1:])).max()
                    return {"seconds": seconds, "margin": float(option_logits[gold] - foil), "answer_index": int(option_logits.argmax()),
                            "option_logits": option_logits.tolist(), "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
                finally:
                    model.language_model.forward = original
                    undo()

            offset = row_index % len(CONDITIONS)
            order = CONDITIONS[offset:] + CONDITIONS[:offset]
            for mode in order:
                measure(mode)
            row = {"video": video_id, "gold_index": gold, "n_options": len(letters), "tokens_before": n_tokens,
                   "tokens_after": keep.numel(), "order": list(order), "conditions": {mode: measure(mode) for mode in order}}
            output.write(json.dumps(row) + "\n"); output.flush()
            if row_index % 10 == 0:
                print(f"{row_index + 1}/{len(videos)}", flush=True)
            del inputs, keep, video
        print("done", flush=True)


if __name__ == "__main__":
    main()
