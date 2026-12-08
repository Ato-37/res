"""Pathway-regularization LoRA fine-tuning of LLaVA-NeXT-7B-Video-FT on TVBench (Action Antonym + Scene Transition dev).
Plan: experiments/2026-12-08_pathway_regularization_training_plan.md. Config: scripts/mtf_v2/configs/pathway_reg_v1.json.

Modes (all write a new directory --out and refuse to overwrite):
  smoke        stage 1: LoRA-init parity, checkpoint-vs-no-checkpoint gradient equality under the block, step time, peak memory
  layer_check  stage 1b: base model on the monitor split; normal vs q2l block in C1 layers, C2 layers, top10, random10
  train        stages 2/3: --cond C0..C4; per-step loss log, monitor eval after each epoch, LoRA adapter saved
  eval         stage 4: --adapter DIR (or none = base); --part monitor|test (test needs --allow_test)

Block = official additive mask that cuts attention from the last position to the question field (question + options),
applied only in the chosen layers/heads, with probability block_prob per training example (shared draws across conditions).
"""
import argparse, functools, json, os, platform, socket, subprocess, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from pathway_reg_lib import (load_config, train_monitor_split, test_items, blocked_heads, epoch_order, block_draw, lr_at,
                             n_optimizer_steps, sha256_file)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["smoke", "layer_check", "train", "eval"], required=True)
ap.add_argument("--config", default=os.path.join(HERE, "configs/pathway_reg_v1.json"))
ap.add_argument("--out", required=True)
ap.add_argument("--cond", default="")
ap.add_argument("--limit", type=int, default=0, help="use only the first N items (stage-2 preliminary runs / smoke)")
ap.add_argument("--epochs", type=int, default=0, help="override config epochs (stage-2 preliminary runs only)")
ap.add_argument("--adapter", default="")
ap.add_argument("--part", choices=["monitor", "test", "transfer"], default="monitor")  # transfer: dev videos of tasks never trained on
ap.add_argument("--allow_test", action="store_true")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()

os.chdir(REPO)
if os.path.exists(a.out):
    raise SystemExit(f"exists {a.out}")
if a.mode == "eval" and a.part == "test" and not a.allow_test:
    raise SystemExit("test split is opened once, after all conditions finished training: pass --allow_test deliberately")
cfg = load_config(a.config)
if a.mode == "train" and a.cond not in cfg["conditions"]:
    raise SystemExit(f"--cond must be one of {list(cfg['conditions'])}")

sys.path.insert(0, os.path.expanduser(os.environ.get("MTF_CODE_DIR", "~/external/map-the-flow-fast")))
import torch
import torch.nn.functional as F
import transformers, peft
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from tasks.eval.eval_utils import conv_templates
from tasks.eval.model_utils import load_model_and_dataset
from analysis.causal_intervention_tools import precompute_attention_masks, find_token_range
from head_mask import install, layer_mask

split = json.load(open(cfg["split"]))
control_sets = json.load(open(cfg["control_sets"]))
train_items, monitor_items = train_monitor_split(split, cfg["tasks"], cfg["monitor_salt"], cfg["monitor_hex_digits"])
assert not set(train_items) & set(monitor_items)
assert not {v for _, v in train_items + monitor_items} & {v for _, v in test_items(split, cfg["tasks"])}

torch.manual_seed(cfg["seed"])
pooling = tuple(cfg["pooling_shape"])
model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path,
    num_frames=cfg["num_frames"], use_lora=False, weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0,
    lora_target_modules=cfg["lora"]["target_modules"], pooling_shape=pooling, force_eager=True)
# fp32 read-out (lm_head frozen; same as the analysis scripts)
lm_head = next(m for n, m in model.named_modules() if n.endswith("lm_head"))
assert lm_head.bias is None and lm_head.weight.dtype == torch.bfloat16
lm_head.forward = lambda hidden, _w=lm_head.weight: F.linear(hidden.float(), _w.float())
llama = model.language_model                    # LlamaForCausalLM, before any PEFT wrapping
layers = llama.model.layers
H = model.config.text_config.num_attention_heads
vocab = processor.tokenizer.get_vocab()
idx_by = defaultdict(dict)
for i, e in enumerate(dataset.data_list):
    idx_by[e["task_type"]].setdefault(e["data"]["video"], i)
for p in model.parameters():
    p.requires_grad_(False)

COND_HEADS = {c: blocked_heads(spec, H, control_sets, cfg["path"]) for c, spec in cfg["conditions"].items()}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def prepare(task, vid):
    ex = dataset[idx_by[task][vid]]
    letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]
    conv = conv_templates["eval_mvbench"].copy()
    conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == model.config.image_token_index)[0].item(); nvis = cfg["num_frames"] * 144
    ntoks = ids.shape[0] + nvis - 1; last = ntoks - 1
    s, e = find_token_range(processor.tokenizer, ids, ex["question"]); question = [x + nvis - 1 for x in range(s, e)]
    assert question[0] >= ph + nvis and question[-1] < last
    return {"task": task, "video": vid, "inputs": inputs, "letters": letters, "gt": gt, "letter_ids": [vocab[l] for l in letters],
            "block": precompute_attention_masks(ntoks, 1, [[last]], [question], model.dtype, model.device),
            "causal": precompute_attention_masks(ntoks, 1, [], [], model.dtype, model.device)}


def masks_for(c, heads_by_layer):
    return {l: (c["block"] if len(hs) == H else layer_mask(c["causal"], c["block"], hs, H)) for l, hs in heads_by_layer.items()}


def last_logits(c, heads_by_layer):
    """Forward with the block installed. Returns (logits at last position [V] fp32, undo). Caller must call undo()
    AFTER backward(): with gradient checkpointing the layers are recomputed during backward and must see the same mask."""
    undo = install(layers, masks_for(c, heads_by_layer)) if heads_by_layer else (lambda: None)
    try:
        out = model(**c["inputs"], use_cache=False)
    except BaseException:
        undo(); raise
    return out.logits[0, -1].float(), undo


def readout(logits, c):
    lp = torch.log_softmax(logits, 0)[c["letter_ids"]]
    g = c["letters"].index(c["gt"])
    margin = (lp[g] - torch.cat([lp[:g], lp[g + 1:]]).max()).item()
    return {"margin": round(margin, 5), "pred": c["letters"][int(lp.argmax())], "correct": bool(lp.argmax().item() == g)}


@torch.no_grad()
def evaluate(c, conds):
    row = {"task": c["task"], "video": c["video"], "gt": c["gt"], "n_options": len(c["letters"])}
    for name in conds:
        logits, undo = last_logits(c, COND_HEADS[name] if name != "normal" else {})
        undo(); r = readout(logits, c)
        row.update({f"{name}_{k}": v for k, v in r.items()})
    return row


def manifest(extra):
    m = {"script": "train_pathway_reg.py", "script_sha256": sha256_file(__file__), "lib_sha256": sha256_file(os.path.join(HERE, "pathway_reg_lib.py")),
         "config": os.path.relpath(a.config, REPO), "config_sha256": sha256_file(a.config), "config_body": cfg, "git_commit": git_commit(), "mode": a.mode,
         "argv": [x.replace(os.path.expanduser("~"), "~") for x in sys.argv[1:]], "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
         "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__, "peft": peft.__version__,
         "model_config_sha256": sha256_file(os.path.join(a.model_path, "config.json")), "readout": "fp32_lm_head", "attn": "eager",
         "n_train": len(train_items), "n_monitor": len(monitor_items), "cond_heads": {k: {str(l): h for l, h in v.items()} for k, v in COND_HEADS.items()},
         "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    m.update(extra)
    return m


def gt_letter_counts(items):
    out = defaultdict(int)
    for t, v in items:
        d = dataset.data_list[idx_by[t][v]]["data"]; cand = [x.lower() for x in d["candidates"]]
        out[f"{t}:{'ABCD'[cand.index(d['answer'].lower())] if d['answer'].lower() in cand else '?'}"] += 1
    return dict(sorted(out.items()))


def wrap_lora():
    torch.manual_seed(cfg["seed"])  # identical LoRA init across conditions
    L = cfg["lora"]
    pc = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, target_modules=L["target_modules"], r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"])
    model.language_model = get_peft_model(llama, pc)
    n = 0
    for name, p in model.language_model.named_parameters():
        if "lora_" in name:
            p.data = p.data.float(); p.requires_grad_(True); n += p.numel()   # peft 0.10 casts LoRA to bf16; keep fp32 master weights
    return n


def set_dropout(p):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = p


def lora_grads():
    return {n: p.grad.detach().float().clone() for n, p in model.language_model.named_parameters() if p.requires_grad and p.grad is not None}


def zero_grads():
    for p in model.parameters():
        p.grad = None


os.makedirs(a.out)
log = open(os.path.join(a.out, "log.jsonl"), "x", encoding="utf-8")
def emit(rec):
    log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)

EVAL_CONDS = ["normal", "C1", "C2", "C3", "C4"]

if a.mode == "smoke":
    items = train_items[: (a.limit or 4)]
    cs = [prepare(t, v) for t, v in items]
    model.eval()
    with torch.no_grad():
        base = [readout(last_logits(c, {})[0], c)["margin"] for c in cs]
    n_lora = wrap_lora()
    model.eval()
    with torch.no_grad():
        wrapped = [readout(last_logits(c, {})[0], c)["margin"] for c in cs]
    parity = max(abs(x - y) for x, y in zip(base, wrapped))
    emit({"check": "lora_init_parity", "max_abs_margin_diff": parity, "pass": parity < 1e-4, "n_lora_params": n_lora})
    # gradient equality: checkpointing on vs off, same example, C1 block, dropout off (train mode is needed for checkpointing)
    model.train(); set_dropout(0.0)
    c = cs[0]; heads = COND_HEADS["C1"]; g = c["letters"].index(c["gt"])
    def grad_with(ckpt, hb):
        zero_grads()
        if ckpt: llama.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else: llama.gradient_checkpointing_disable()
        logits, undo = last_logits(c, hb)
        try: (-torch.log_softmax(logits, 0)[c["letter_ids"][g]]).backward()
        finally: undo()
        return lora_grads()
    # (i) count how often the installed mask is substituted in each blocked layer: forward + recompute-in-backward = 2 per layer
    calls = defaultdict(int); real_install = install
    def counting_install(layer_list, masks):
        undo_inner = real_install(layer_list, masks); saved = {}
        for l in masks:
            f = layer_list[l].self_attn.forward; saved[l] = f
            def w(*args, _f=f, _l=l, **kw):
                if kw["position_ids"].size(-1) == kw["attention_mask"].size(-1): calls[_l] += 1
                return _f(*args, **kw)
            layer_list[l].self_attn.forward = w
        def undo():
            for l, f in saved.items(): layer_list[l].self_attn.forward = f
            undo_inner()
        return undo
    globals()["install"] = counting_install
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    g_ck = grad_with(True, heads); t_step = time.time() - t0; mem_ck = torch.cuda.max_memory_allocated() / 2**30
    globals()["install"] = real_install
    ok_calls = sorted(calls) == sorted(heads) and all(v == 2 for v in calls.values())
    emit({"check": "mask_applied_in_forward_and_recompute", "calls_per_layer": dict(calls), "pass": ok_calls})
    g_unblk = grad_with(True, {})
    def rel(x, y):
        num = sum(float((x[k] - y[k]).norm() ** 2) for k in x) ** 0.5; den = sum(float(x[k].norm() ** 2) for k in x) ** 0.5
        return num / max(den, 1e-30)
    r_blk = rel(g_ck, g_unblk)
    # (ii) direct gradient comparison without checkpointing (may not fit in 24 GB: then recorded as skipped, (i) stays the test)
    try:
        g_no = grad_with(False, heads); mem_no = torch.cuda.max_memory_allocated() / 2**30
        r_same = rel(g_ck, g_no)
        emit({"check": "grad_ckpt_vs_nockpt_under_C1_block", "rel_diff": r_same, "pass": r_same < 1e-2, "n_grad_tensors": len(g_ck)})
        del g_no
    except torch.cuda.OutOfMemoryError:
        zero_grads(); torch.cuda.empty_cache(); r_same = None; mem_no = None
        emit({"check": "grad_ckpt_vs_nockpt_under_C1_block", "skipped": "OOM without checkpointing"})
    emit({"check": "grad_blocked_vs_unblocked", "rel_diff": r_blk, "pass": r_blk > (10 * r_same if r_same is not None else 1e-3)})
    llama.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.reset_peak_memory_stats()
    set_dropout(cfg["lora"]["dropout"])
    times = []
    for c in cs:
        torch.cuda.synchronize(); t0 = time.time(); zero_grads()
        logits, undo = last_logits(c, heads)
        try: (-torch.log_softmax(logits, 0)[c["letter_ids"][c["letters"].index(c["gt"])]]).backward()
        finally: undo()
        torch.cuda.synchronize(); times.append(time.time() - t0)
    t0 = time.time(); prepare(*items[0]); t_prep = time.time() - t0
    emit({"check": "cost", "fwd_bwd_sec_ckpt": [round(x, 3) for x in times], "prepare_sec": round(t_prep, 3), "first_step_sec": round(t_step, 3),
          "peak_mem_gib_ckpt": round(mem_ck, 2), "peak_mem_gib_nockpt": mem_no and round(mem_no, 2), "peak_mem_gib_train_steps": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
    json.dump(manifest({"items": items}), open(os.path.join(a.out, "manifest.json"), "x"), indent=1)

elif a.mode == "layer_check":
    model.eval()
    items = monitor_items[: a.limit] if a.limit else monitor_items
    json.dump(manifest({"part": "monitor", "n_items": len(items)}), open(os.path.join(a.out, "manifest.json"), "x"), indent=1)
    for t, v in items:
        emit(evaluate(prepare(t, v), EVAL_CONDS))

elif a.mode == "train":
    O = cfg["optim"]; epochs = a.epochs or O["epochs"]
    items = train_items[: a.limit] if a.limit else train_items
    mon = monitor_items[: max(8, a.limit // 4)] if a.limit else monitor_items
    n_lora = wrap_lora()
    llama.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=O["lr"], weight_decay=O["weight_decay"])
    total = n_optimizer_steps(len(items), epochs, O["grad_accum"])
    heads = COND_HEADS[a.cond]
    json.dump(manifest({"cond": a.cond, "epochs": epochs, "n_items": len(items), "n_monitor_eval": len(mon), "optimizer_steps": total,
                        "n_lora_params": n_lora, "gt_letter_counts": gt_letter_counts(items)}), open(os.path.join(a.out, "manifest.json"), "x"), indent=1)
    step = 0; t_start = time.time()
    for ep in range(epochs):
        model.train()
        order = epoch_order(len(items), cfg["seed"], ep)
        acc_loss = []; zero_grads()
        for k, i in enumerate(order):
            c = prepare(*items[i])
            blk = bool(heads) and block_draw(cfg["seed"], ep, i, cfg["block_prob"])
            logits, undo = last_logits(c, heads if blk else {})
            try:
                loss = -torch.log_softmax(logits, 0)[c["letter_ids"][c["letters"].index(c["gt"])]]
                (loss / O["grad_accum"]).backward()
            finally:
                undo()
            acc_loss.append(loss.item())
            emit({"ep": ep, "k": k, "item": i, "blocked": blk, "loss": round(loss.item(), 5)})
            if (k + 1) % O["grad_accum"] == 0 or k + 1 == len(order):
                lr = lr_at(step, total, O["lr"], O["warmup_ratio"], O["min_lr_ratio"])
                for gr in opt.param_groups: gr["lr"] = lr
                if O["max_grad_norm"] > 0: torch.nn.utils.clip_grad_norm_(params, O["max_grad_norm"])
                gn = float(torch.norm(torch.stack([p.grad.norm() for p in params if p.grad is not None])))
                opt.step(); zero_grads()
                emit({"opt_step": step, "lr": lr, "grad_norm": round(gn, 6), "mean_loss": round(sum(acc_loss) / len(acc_loss), 5),
                      "elapsed_min": round((time.time() - t_start) / 60, 2)})
                acc_loss = []; step += 1
        if ep not in cfg.get("monitor_epochs", range(epochs)) and ep != epochs - 1:
            continue
        model.eval()
        rows = [evaluate(prepare(t, v), EVAL_CONDS) for t, v in mon]
        for r in rows: emit({"monitor_ep": ep, **r})
        n = len(rows)
        emit({"monitor_summary_ep": ep, "n": n, "acc_normal": sum(r["normal_correct"] for r in rows) / n,
              "mean_margin_normal": sum(r["normal_margin"] for r in rows) / n,
              **{f"mean_abs_shift_{x}": sum(abs(r[f"{x}_margin"] - r["normal_margin"]) for r in rows) / n for x in EVAL_CONDS[1:]}})
    model.language_model.save_pretrained(os.path.join(a.out, "adapter"))
    emit({"done": True, "optimizer_steps": step, "minutes": round((time.time() - t_start) / 60, 2)})

elif a.mode == "eval":
    if a.adapter:
        model.language_model = PeftModel.from_pretrained(llama, a.adapter)
    model.eval()
    TRANSFER = ["Moving Direction", "Action Sequence", "Object Count"]
    items = {"monitor": lambda: monitor_items, "test": lambda: test_items(split, cfg["tasks"]),
             "transfer": lambda: [(t, v) for t in TRANSFER for v in split["tasks"][t]["dev"]]}[a.part]()
    conds = ["normal"] if a.part == "transfer" else EVAL_CONDS
    json.dump(manifest({"part": a.part, "adapter": (a.adapter or "none").replace(os.path.expanduser("~"), "~"), "adapter_sha256": sha256_file(os.path.join(a.adapter, "adapter_model.safetensors")) if a.adapter else None,
                        "n_items": len(items)}), open(os.path.join(a.out, "manifest.json"), "x"), indent=1)
    for t, v in items:
        emit(evaluate(prepare(t, v), conds))

log.close()
