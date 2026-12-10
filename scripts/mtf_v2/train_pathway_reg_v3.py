"""Pathway-regularization LoRA fine-tuning v3: 5 TVBench tasks, option-order augmentation, order-balanced evaluation.
Protocol: experiments/2026-12-09_pathway_reg_v3_protocol.md. Config: scripts/mtf_v2/configs/pathway_reg_v3.json.
(The v2 script train_pathway_reg.py is kept unchanged; its smoke checks of the gradient-checkpointing/mask mechanism apply unchanged.)

Modes (each writes a new directory --out; never overwrites):
  smoke        option-permutation check on every task (gold option text preserved, dataset restored), LoRA-init parity
  layer_check  stage 1b: base model on the monitor split, original order; normal vs the C1/C2 blocks
  train        --cond C0|C1|C2 --seed S ; one example per step, accumulation from config; monitor eval after config monitor_epochs
  eval         --adapter DIR (omit = base model); --part monitor|test (test needs --allow_test); all orders
"""
import argparse, json, os, platform, socket, subprocess, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from pathway_reg_lib import (load_config, train_monitor_split, test_items, blocked_heads, epoch_order, block_draw, lr_at,
                             n_optimizer_steps, sha256_file, option_order, eval_orders)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["smoke", "layer_check", "train", "eval", "pathid"], required=True)
ap.add_argument("--config", default=os.path.join(HERE, "configs/pathway_reg_v3.json"))
ap.add_argument("--out", required=True)
ap.add_argument("--cond", default="")
ap.add_argument("--seed", type=int, default=None, help="overrides config seed (LoRA init, example order, block draws, option orders)")
ap.add_argument("--limit", type=int, default=0, help="first N items only (smoke / pilot)")
ap.add_argument("--epochs", type=int, default=0, help="override epochs (pilot only)")
ap.add_argument("--adapter", default="")
ap.add_argument("--part", choices=["monitor", "test"], default="monitor")
ap.add_argument("--allow_test", action="store_true")
ap.add_argument("--pathid_n", type=int, default=30, help="pathid: items per task from train+monitor (never test)")
ap.add_argument("--pathid_win", type=int, default=4, help="pathid: layer-window size")
ap.add_argument("--blank_video", action="store_true", help="adaptation check B: replace every frame with a black image of the same size (question/options unchanged)")
ap.add_argument("--model_path", default=os.path.expanduser(os.environ.get("MTF_MODEL_PATH", "~/external/models/LLaVA-NeXT-7B-Video-FT")))
a = ap.parse_args()

os.chdir(REPO)
if os.path.exists(a.out):
    raise SystemExit(f"exists {a.out}")
if a.mode == "eval" and a.part == "test" and not a.allow_test:
    raise SystemExit("test split is opened once, after all conditions finished training: pass --allow_test deliberately")
cfg = load_config(a.config)
if a.seed is not None:
    cfg["seed"] = a.seed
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
train_items, monitor_items = train_monitor_split(split, cfg["tasks"], cfg["monitor_salt"], cfg["monitor_hex_digits"], cfg["exclude_dev_videos_in_any_test"])
TEST = test_items(split, cfg["tasks"])
assert not set(train_items) & set(monitor_items)
assert not {v for _, v in train_items + monitor_items} & {v for _, v in TEST}

torch.manual_seed(cfg["seed"])
pooling = tuple(cfg["pooling_shape"])
model, processor, dataset = load_model_and_dataset(rank=0, world_size=1, pretrained_model_name_or_path=a.model_path,
    num_frames=cfg["num_frames"], use_lora=False, weight_dir=a.model_path, dataset_name="tvbench", lora_alpha=0,
    lora_target_modules=cfg["lora"]["target_modules"], pooling_shape=pooling, force_eager=True)
lm_head = next(m for n, m in model.named_modules() if n.endswith("lm_head"))
assert lm_head.bias is None and lm_head.weight.dtype == torch.bfloat16
lm_head.forward = lambda hidden, _w=lm_head.weight: F.linear(hidden.float(), _w.float())  # fp32 read-out
llama = model.language_model
layers = llama.model.layers
H = model.config.text_config.num_attention_heads
vocab = processor.tokenizer.get_vocab()
idx_by = defaultdict(dict)
for i, e in enumerate(dataset.data_list):
    idx_by[e["task_type"]].setdefault(e["data"]["video"], i)  # first question per video
for p in model.parameters():
    p.requires_grad_(False)

CONTROL_SETS = {}
if cfg.get("control_sets"):  # v3h: head-level conditions need the frozen head sets
    assert sha256_file(cfg["control_sets"]) == cfg["control_sets_sha256"], "head-set file SHA-256 mismatch"
    CONTROL_SETS = json.load(open(cfg["control_sets"]))
COND_HEADS = {c: blocked_heads(spec, H, CONTROL_SETS, cfg["path"]) for c, spec in cfg["conditions"].items()}
BLOCK_CONDS = [c for c, h in COND_HEADS.items() if h]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def n_options(task, vid):
    return len(dataset.data_list[idx_by[task][vid]]["data"]["candidates"])


def prepare(task, vid, order=None):
    """order[j] = index of the original option shown at position j (None = original order)."""
    i = idx_by[task][vid]; data = dataset.data_list[i]["data"]; orig = data["candidates"]
    if order is not None:
        assert sorted(order) == list(range(len(orig)))
        data["candidates"] = [orig[j] for j in order]
    try:
        ex = dataset[i]
    finally:
        data["candidates"] = orig
    if a.blank_video:
        from PIL import Image
        ex["video_pils"] = [Image.new("RGB", im.size, (0, 0, 0)) for im in ex["video_pils"]]
    letters = list("ABCD"[:1 + len(ex["false_options"])]); gt = ex["answer"][1]
    assert gt in letters, (task, vid, ex["answer"])
    conv = conv_templates["eval_mvbench"].copy()
    conv.user_query(ex["question"], None, "\nOnly give the best option.", is_mm=True); conv.assistant_response("Best option:(")
    inputs = processor(text=conv.get_prompt(), images=ex["video_pils"], return_tensors="pt").to(model.device); inputs["media_type"] = "video"
    ids = inputs["input_ids"][0]; ph = torch.where(ids == model.config.image_token_index)[0].item(); nvis = cfg["num_frames"] * 144
    ntoks = ids.shape[0] + nvis - 1; last = ntoks - 1
    s, e = find_token_range(processor.tokenizer, ids, ex["question"]); question = [x + nvis - 1 for x in range(s, e)]
    assert question[0] >= ph + nvis and question[-1] < last
    return {"ph": ph, "nvis": nvis, "last": last, "question": question, "task": task, "video": vid, "inputs": inputs, "letters": letters, "gt": gt, "letter_ids": [vocab[l] for l in letters],
            "answer_text": ex["answer"][4:], "question_text": ex["question"],
            "block": precompute_attention_masks(ntoks, 1, [[last]], [question], model.dtype, model.device),
            "causal": precompute_attention_masks(ntoks, 1, [], [], model.dtype, model.device)}


def masks_for(c, heads_by_layer):
    return {l: (c["block"] if len(hs) == H else layer_mask(c["causal"], c["block"], hs, H)) for l, hs in heads_by_layer.items()}


def last_logits(c, heads_by_layer):
    """Forward with the block installed -> (fp32 logits at the last position, undo). undo() must run AFTER backward():
    with gradient checkpointing the layers are recomputed during backward and must see the same mask."""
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
def evaluate(task, vid, all_orders=True):
    """One row per order. Block conditions are evaluated on the original order only (order_idx 0)."""
    n = n_options(task, vid); rows = []
    for k, order in enumerate(eval_orders(n) if all_orders else eval_orders(n)[:1]):
        c = prepare(task, vid, order)
        row = {"task": task, "video": vid, "order_idx": k, "order": order, "gt": c["gt"], "n_options": n}
        for name in ["normal"] + (BLOCK_CONDS if k == 0 else []):
            logits, undo = last_logits(c, COND_HEADS[name] if name != "normal" else {})
            undo(); row.update({f"{name}_{key}": v for key, v in readout(logits, c).items()})
        rows.append(row)
    return rows


def manifest(extra):
    m = {"script": "train_pathway_reg_v3.py", "script_sha256": sha256_file(__file__), "lib_sha256": sha256_file(os.path.join(HERE, "pathway_reg_lib.py")),
         "config": os.path.relpath(a.config, REPO), "config_sha256": sha256_file(a.config), "config_body": cfg, "seed": cfg["seed"], "git_commit": git_commit(), "mode": a.mode,
         "argv": [x.replace(os.path.expanduser("~"), "~") for x in sys.argv[1:]], "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0),
         "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__, "peft": peft.__version__,
         "model_config_sha256": sha256_file(os.path.join(a.model_path, "config.json")), "model_location": "local" if a.model_path.startswith("/var/tmp") else "nas", "tvbench_location": "local" if os.environ.get("MTF_TVBENCH_DIR", "").startswith("/var/tmp") else "nas", "readout": "fp32_lm_head", "attn": "eager",
         "n_train": len(train_items), "n_monitor": len(monitor_items), "n_test": len(TEST),
         "n_train_by_task": {t: sum(1 for x, _ in train_items if x == t) for t in cfg["tasks"]},
         "cond_heads": {k: {str(l): h for l, h in v.items()} for k, v in COND_HEADS.items()}, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    m.update(extra)
    return m


def wrap_lora():
    torch.manual_seed(cfg["seed"])  # identical LoRA init across conditions for a given seed
    L = cfg["lora"]
    pc = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, target_modules=L["target_modules"], r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"])
    model.language_model = get_peft_model(llama, pc)
    n = 0
    for name, p in model.language_model.named_parameters():
        if "lora_" in name:
            p.data = p.data.float(); p.requires_grad_(True); n += p.numel()  # fp32 master LoRA weights (peft 0.10 casts to bf16)
    return n


def zero_grads():
    for p in model.parameters():
        p.grad = None


os.makedirs(a.out)
log = open(os.path.join(a.out, "log.jsonl"), "x", encoding="utf-8")
def emit(rec):
    log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)


if a.mode == "smoke":
    for t in cfg["tasks"]:
        v = next(v for tt, v in train_items if tt == t); n = n_options(t, v)
        ref_text = prepare(t, v)["answer_text"]
        cs = [prepare(t, v, o) for o in eval_orders(n)]
        gts = [c["gt"] for c in cs]
        emit({"check": "option_permutation", "task": t, "n_options": n, "gold_letters_over_orders": gts, "gold_text": ref_text[:40],
              "pass": all(c["answer_text"] == ref_text for c in cs) and len(set(gts)) == (2 if n == 2 else n)})
    ids_before = [json.dumps(dataset.data_list[i]["data"]["candidates"]) for i in range(len(dataset.data_list))]
    prepare(*train_items[0], option_order(0, 0, 0, n_options(*train_items[0])))
    ids_after = [json.dumps(dataset.data_list[i]["data"]["candidates"]) for i in range(len(dataset.data_list))]
    emit({"check": "dataset_restored_after_permutation", "pass": ids_before == ids_after})
    items = train_items[: (a.limit or 3)]
    model.eval()
    with torch.no_grad():
        b = [readout(last_logits(prepare(t, v), {})[0], prepare(t, v))["margin"] for t, v in items]
    wrap_lora(); model.eval()
    with torch.no_grad():
        w = [readout(last_logits(prepare(t, v), {})[0], prepare(t, v))["margin"] for t, v in items]
    emit({"check": "lora_init_parity", "max_abs_margin_diff": max(abs(x - y) for x, y in zip(b, w)), "pass": max(abs(x - y) for x, y in zip(b, w)) < 1e-4})
    json.dump(manifest({}), open(os.path.join(a.out, "manifest.json"), "x"), indent=1)

elif a.mode == "layer_check":
    model.eval()
    items = monitor_items[: a.limit] if a.limit else monitor_items
    json.dump(manifest({"part": "monitor", "n_items": len(items)}), open(os.path.join(a.out, "manifest.json"), "x"), indent=1)
    for t, v in items:
        for row in evaluate(t, v, all_orders=False):
            emit(row)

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
    json.dump(manifest({"cond": a.cond, "epochs": epochs, "n_items": len(items), "n_monitor_eval": len(mon), "optimizer_steps": total, "n_lora_params": n_lora}),
              open(os.path.join(a.out, "manifest.json"), "x"), indent=1)
    step = 0; t_start = time.time()
    for ep in range(epochs):
        model.train()
        order = epoch_order(len(items), cfg["seed"], ep)
        acc_loss = []; zero_grads()
        for k, i in enumerate(order):
            t, v = items[i]
            c = prepare(t, v, option_order(cfg["seed"], ep, i, n_options(t, v)))
            blk = bool(heads) and block_draw(cfg["seed"], ep, i, cfg["block_prob"])
            logits, undo = last_logits(c, heads if blk else {})
            try:
                loss = -torch.log_softmax(logits, 0)[c["letter_ids"][c["letters"].index(c["gt"])]]
                (loss / O["grad_accum"]).backward()
            finally:
                undo()
            acc_loss.append(loss.item())
            emit({"ep": ep, "k": k, "item": i, "task": t, "blocked": blk, "loss": round(loss.item(), 5)})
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
        rows = [r for t, v in mon for r in evaluate(t, v, all_orders=False)]
        for r in rows: emit({"monitor_ep": ep, **r})
        n = len(rows)
        emit({"monitor_summary_ep": ep, "n": n, "acc_normal": sum(r["normal_correct"] for r in rows) / n,
              **{f"mean_abs_shift_{x}": sum(abs(r[f"{x}_margin"] - r["normal_margin"]) for r in rows) / n for x in BLOCK_CONDS}})
    model.language_model.save_pretrained(os.path.join(a.out, "adapter"))
    emit({"done": True, "optimizer_steps": step, "minutes": round((time.time() - t_start) / 60, 2)})

elif a.mode == "eval":
    if a.adapter:
        model.language_model = PeftModel.from_pretrained(llama, a.adapter)
    model.eval()
    items = monitor_items if a.part == "monitor" else TEST
    if a.limit: items = items[: a.limit]
    json.dump(manifest({"part": a.part, "adapter": (a.adapter or "none").replace(os.path.expanduser("~"), "~"),
                        "adapter_sha256": sha256_file(os.path.join(a.adapter, "adapter_model.safetensors")) if a.adapter else None, "n_items": len(items)}),
              open(os.path.join(a.out, "manifest.json"), "x"), indent=1)
    for t, v in items:
        for row in evaluate(t, v):
            emit(row)

elif a.mode == "pathid":
    # Re-identification of effective pathways (protocol: 2026-12-09_pathway_reg_v3_protocol.md, "有効経路の再特定"). Base model, no adapter,
    # items from train+monitor only (test is never touched). For every item and (reduced) order, block ALL heads of a layer window on one of
    # three pathways and log the answer margin: qL = last<-question, vL = last<-video, vQ = question<-video.
    import hashlib
    model.eval()
    pool = train_items + monitor_items
    items = []
    for t in cfg["tasks"]:
        vs = sorted([x for x in pool if x[0] == t], key=lambda x: hashlib.sha256(f"pathid-v1|{x[0]}|{x[1]}".encode()).hexdigest())
        items += vs[: a.pathid_n]
    if a.limit: items = items[: a.limit]
    W = a.pathid_win; wins = [list(range(s, min(s + W, len(layers)))) for s in range(0, len(layers), W)]
    json.dump(manifest({"n_items": len(items), "windows": wins, "paths": ["qL", "vL", "vQ"], "adapter": "none"}), open(os.path.join(a.out, "manifest.json"), "x"), indent=1)
    allh = list(range(H))
    for t, v in items:
        n = n_options(t, v); ords = eval_orders(n); ords = ords if n == 2 else [ords[0], ords[2]]
        for k, order in enumerate(ords):
            with torch.no_grad():
                c = prepare(t, v, order)
                vid = list(range(c["ph"], c["ph"] + c["nvis"]))
                pm = {"qL": precompute_attention_masks(c["causal"].shape[-1], 1, [[c["last"]]], [c["question"]], model.dtype, model.device),
                      "vL": precompute_attention_masks(c["causal"].shape[-1], 1, [[c["last"]]], [vid], model.dtype, model.device),
                      "vQ": precompute_attention_masks(c["causal"].shape[-1], 1, [c["question"]], [vid], model.dtype, model.device)}
                lg, undo = last_logits(c, {}); undo(); row = {"task": t, "video": v, "order_idx": k, "order": order, "gt": c["gt"], "n_options": n, "normal": readout(lg, c), "blocked": {}}
                for pname, m in pm.items():
                    cc = dict(c, block=m); res = []
                    for w in wins:
                        lg, undo = last_logits(cc, {l: allh for l in w}); undo(); res.append(readout(lg, c))
                    row["blocked"][pname] = res
            emit(row)


log.close()
