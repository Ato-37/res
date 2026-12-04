"""CPU-only synthetic parity diagnosis for Llama video-token pruning.

Runs tiny eager Llama models in fp32 and bf16. Compares post-boundary
video-key masking with physical token removal while retaining original
position IDs and the corresponding square submatrix of the original causal
mask. Also runs an intentionally renumbered-position negative control.

This is an implementation check only; it is not evidence about the video
model or the failed dev video.
"""
import functools
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM


def build(dtype):
    torch.manual_seed(20261204)
    cfg = LlamaConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=64, attention_dropout=0.0,
        _attn_implementation="eager", use_cache=False,
    )
    model = LlamaForCausalLM(cfg).to(dtype=dtype).eval()
    return model


def run(model, embeds, mask, pos, keep, video, mode, boundary=1, renumber=False):
    layers = model.model.layers
    saved, seen = {}, []
    for i in range(boundary, len(layers)):
        layer = layers[i]
        old = layer.forward
        saved[i] = old

        @functools.wraps(old)
        def wrapped(hidden_states, *args, _old=old, _i=i, **kwargs):
            if args:
                raise AssertionError("unexpected positional decoder args")
            am = kwargs["attention_mask"]
            pi = kwargs["position_ids"]
            if mode == "block":
                am = am.clone()
                am[..., video] = torch.finfo(am.dtype).min
                kwargs["attention_mask"] = am
            elif mode in ("drop", "renumbered", "bad_mask"):
                if _i == boundary:
                    hidden_states = hidden_states.index_select(1, keep)
                compact_mask = am.index_select(-2, keep).index_select(-1, keep)
                if mode == "bad_mask":
                    # Negative control: erroneously remove the final retained
                    # key. This must visibly alter the readout.
                    compact_mask[..., -1] = torch.finfo(compact_mask.dtype).min
                kwargs["attention_mask"] = compact_mask
                kwargs["position_ids"] = (
                    torch.arange(keep.numel()).view(1, -1)
                    if (renumber or mode == "renumbered") else pi.index_select(-1, keep)
                )
                seen.append((kwargs["attention_mask"].shape, kwargs["position_ids"].clone()))
            elif mode != "plain":
                raise ValueError(mode)
            return _old(hidden_states, **kwargs)

        layer.forward = wrapped
    try:
        out = model.model(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                          use_cache=False, return_dict=True)
        # FP32 readout keeps this diagnostic sensitive to hidden-state differences.
        logits = F.linear(model.model.norm(out.last_hidden_state[:, -1]).float(),
                          model.lm_head.weight.float())
        return logits.detach(), seen
    finally:
        for i, old in saved.items():
            layers[i].forward = old


def main():
    torch.set_num_threads(1)
    seq, boundary = 132, 1
    # Layout approximates the production geometry: text prefix [0:3], a long
    # video span, then six suffix tokens. The large removed positional gap makes
    # a renumbering mistake testable without loading a video model.
    video = torch.arange(3, 126)
    keep = torch.cat((torch.arange(3), torch.arange(126, seq)))
    pos = torch.arange(seq).view(1, -1)
    # Use deterministic, nonzero embeddings. The model creates the eager causal
    # mask from this 2D padding mask, just as LlamaModel does in production.
    torch.manual_seed(719)
    raw = torch.randn(1, seq, 32)
    reports = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = build(dtype)
        embeds = raw.to(dtype)
        padding = torch.ones((1, seq), dtype=torch.long)
        ref, _ = run(model, embeds, padding, pos, keep, video, "block", boundary)
        compact, traces = run(model, embeds, padding, pos, keep, video, "drop", boundary)
        wrong_pos, _ = run(model, embeds, padding, pos, keep, video, "renumbered", boundary)
        wrong_mask, _ = run(model, embeds, padding, pos, keep, video, "bad_mask", boundary)
        good_err = float((ref - compact).abs().max().detach())
        wrong_err = float((ref - wrong_pos).abs().max().detach())
        mask_err = float((ref - wrong_mask).abs().max().detach())
        expected_pos = pos.index_select(-1, keep)
        assert traces and all(torch.equal(t[1], expected_pos) for t in traces)
        assert all(t[0][-2:] == (keep.numel(), keep.numel()) for t in traces)
        assert mask_err > 1e-4, f"negative-control mask defect was not detected: {dtype} {mask_err}"
        reports[str(dtype).removeprefix("torch.")] = {
            "block_vs_drop_max_abs_logit_error": good_err,
            "block_vs_renumbered_max_abs_logit_error": wrong_err,
            "block_vs_intentionally_bad_mask_max_abs_logit_error": mask_err,
            "retained_positions": expected_pos.tolist()[0],
            "mask_shape_at_pruned_layers": list(traces[0][0]),
        }
    print(reports)
    print("PASS: retained-position and mask-slicing invariants; synthetic CPU diagnostic only")


if __name__ == "__main__":
    main()
