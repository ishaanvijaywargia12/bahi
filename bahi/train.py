"""LoRA fine-tuning of Qwen3-VL-2B on invoice image -> JSON, in plain PyTorch on Apple MPS.

    python -m bahi.train --name lora-r16 --epochs 1            # start (or resume) a run
    python -m bahi.train --name lora-r16 --epochs 1 --max-steps 5 --probe   # quick memory/speed probe

Why a hand-written loop instead of HF Trainer: every step is visible (masking, accumulation,
checkpointing, resume), which is easier to explain and to debug on MPS.

Design:
- Base weights frozen in bf16; LoRA adapters (fp32) on the language model's attention + MLP projections.
  The vision tower is frozen: it already reads text; what's missing is GST knowledge and output format.
- Batch size 1 (every invoice has a different image size) with gradient accumulation.
- Loss only on the answer tokens: the prompt and image tokens get label -100.
- Resumable: every --save-every optimizer steps we save adapter + optimizer + scheduler + RNG + position.
  The data order is a fixed permutation per epoch, so resuming continues exactly where it stopped.
- Logs to runs/<name>/log.jsonl (train loss, lr, s/step, memory) and val loss to the same file.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import os

# cap the MPS allocator (fraction of the recommended working set) so the OS never swaps
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.9")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.7")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from bahi.model import BASE_MODEL, DEFAULT_MAX_PIXELS, build_messages, device, fit_pixels
from bahi.schema import PROMPT, to_target

LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


# ---------------- data ----------------

def load_rows(data_dir: str, split: str) -> list[dict]:
    path = Path(data_dir) / split / "labels.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for r in rows:
        r["path"] = str(Path(data_dir) / split / r["image"])
    return sorted(rows, key=lambda r: r["id"])


def encode(processor, row: dict, max_pixels: int) -> dict[str, torch.Tensor]:
    """Prompt (with image) followed by the target JSON; labels mask everything but the answer.

    The prompt is processed exactly as at inference time (same chat template, same pixel budget),
    then the answer tokens + <|im_end|> are appended. Only those answer tokens are learned.
    """
    img = fit_pixels(Image.open(row["path"]), max_pixels)
    prompt_text = processor.apply_chat_template(build_messages(PROMPT), tokenize=False, add_generation_prompt=True)
    enc = processor(text=[prompt_text], images=[img], return_tensors="pt")
    answer = to_target(row["target"]) + "<|im_end|>"
    ans_ids = processor.tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"]
    input_ids = torch.cat([enc["input_ids"], ans_ids], dim=1)
    labels = torch.cat([torch.full_like(enc["input_ids"], -100), ans_ids], dim=1)
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "pixel_values": enc["pixel_values"],
        "image_grid_thw": enc["image_grid_thw"],
    }
    if "mm_token_type_ids" in enc:  # marks image tokens for M-RoPE; answer tokens are text (0)
        batch["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"], torch.zeros_like(ans_ids)], dim=1)
    return batch


def epoch_order(n: int, epoch: int, seed: int) -> list[int]:
    idx = list(range(n))
    random.Random(seed * 1000 + epoch).shuffle(idx)
    return idx


# ---------------- model ----------------

def build_model(rank: int, alpha: int, dropout: float, grad_ckpt: bool = True):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS,
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.to(device())
    return model, processor


def mem_gb() -> float:
    return torch.mps.driver_allocated_memory() / 1e9 if device() == "mps" else 0.0


@torch.no_grad()
def val_loss(model, processor, rows: list[dict], max_pixels: int) -> float:
    model.eval()
    tot, n = 0.0, 0
    for r in rows:
        b = {k: v.to(model.device) for k, v in encode(processor, r, max_pixels).items()}
        out = model(**b)
        ntok = int((b["labels"] != -100).sum())
        tot += out.loss.item() * ntok
        n += ntok
        del out, b
        if device() == "mps":
            torch.mps.empty_cache()
    model.train()
    return tot / n


# ---------------- checkpointing ----------------

def save_ckpt(run: Path, tag: str, model, opt, sched, state: dict) -> Path:
    d = run / tag
    d.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(d)  # adapter weights + adapter_config.json only (~70 MB at r=16)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "state": state,
                "py_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                "mps_rng": torch.mps.get_rng_state() if device() == "mps" else None}, d / "trainer_state.pt")
    return d


def latest_ckpt(run: Path) -> Path | None:
    cks = sorted(run.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))
    cks = [c for c in cks if (c / "trainer_state.pt").exists()]
    return cks[-1] if cks else None


# ---------------- main loop ----------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = no cap)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    ap.add_argument("--save-every", type=int, default=25, help="optimizer steps between checkpoints")
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--val-n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="no checkpoints/val; print speed and memory")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="faster but needs more memory")
    a = ap.parse_args()

    run = Path("runs") / a.name
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    train_rows = load_rows(a.data, "train")
    val_rows = load_rows(a.data, "val")[: a.val_n]
    per_epoch = len(train_rows) // a.accum
    total_steps = math.ceil(a.epochs * per_epoch)
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)

    t_load = time.time()
    model, processor = build_model(a.rank, a.alpha, a.dropout, grad_ckpt=not a.no_grad_ckpt)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"loaded in {time.time() - t_load:.1f}s; trainable {trainable / 1e6:.1f}M / {total / 1e6:.0f}M "
          f"({100 * trainable / total:.2f}%)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)

    def lr_at(step: int) -> float:  # linear warmup, cosine decay to 10%
        if step < a.warmup:
            return (step + 1) / a.warmup
        prog = (step - a.warmup) / max(1, total_steps - a.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    state = {"step": 0, "micro": 0, "best_val": float("inf"), "wall_s": 0.0}

    ck = None if a.probe else latest_ckpt(run)
    if ck:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(model, load_file(ck / "adapter_model.safetensors"))
        ts = torch.load(ck / "trainer_state.pt", weights_only=False)
        opt.load_state_dict(ts["opt"])
        sched.load_state_dict(ts["sched"])
        state = ts["state"]
        random.setstate(ts["py_rng"])
        torch.set_rng_state(ts["torch_rng"])
        if ts.get("mps_rng") is not None:  # LoRA dropout runs on the GPU and uses this generator
            torch.mps.set_rng_state(ts["mps_rng"])
        # steps logged after this checkpoint will be redone: drop them so the log has no duplicates
        logf = run / "log.jsonl"
        if logf.exists():
            keep = [l for l in logf.read_text().splitlines() if l.strip() and json.loads(l)["step"] <= state["step"]]
            logf.write_text("".join(l + "\n" for l in keep))
        print(f"resumed from {ck} at step {state['step']}", flush=True)
    else:
        (run / "config.json").write_text(json.dumps({**vars(a), "total_steps": total_steps,
                                                     "trainable_params": trainable, "base_model": BASE_MODEL},
                                                    indent=1))

    log = (run / "log.jsonl").open("a")
    model.train()
    accum_loss, accum_tok = 0.0, 0
    t_step = time.time()
    seg_start = time.time()
    while state["step"] < total_steps:
        epoch, pos = divmod(state["micro"], len(train_rows))
        row = train_rows[epoch_order(len(train_rows), epoch, a.seed)[pos]]
        b = {k: v.to(model.device) for k, v in encode(processor, row, a.max_pixels).items()}
        out = model(**b)
        ntok = int((b["labels"] != -100).sum())
        seq_len = int(b["input_ids"].shape[1])
        (out.loss / a.accum).backward()
        accum_loss += out.loss.item() * ntok
        accum_tok += ntok
        state["micro"] += 1
        del out, b
        if device() == "mps":
            # Every invoice has a different sequence length, so MPS's caching allocator keeps
            # growing (14 -> 20 GB in 7 steps) until macOS swaps and steps slow 10x. Releasing the
            # cache each micro-step costs ~1-2% speed and keeps memory flat.
            torch.mps.empty_cache()
        if state["micro"] % a.accum:
            continue

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        state["step"] += 1
        now = time.time()
        rec = {"step": state["step"], "epoch": state["micro"] / len(train_rows),
               "loss": accum_loss / accum_tok, "lr": sched.get_last_lr()[0],
               "s_per_step": now - t_step, "mem_gb": round(mem_gb(), 2), "seq_len": seq_len}
        t_step = now
        accum_loss, accum_tok = 0.0, 0
        print(json.dumps(rec), flush=True)
        if a.probe:
            continue
        log.write(json.dumps(rec) + "\n")
        log.flush()

        last = state["step"] == total_steps
        if state["step"] % a.val_every == 0 or last:
            vl = val_loss(model, processor, val_rows, a.max_pixels)
            vrec = {"step": state["step"], "val_loss": vl}
            print(json.dumps(vrec), flush=True)
            log.write(json.dumps(vrec) + "\n")
            log.flush()
            if vl < state["best_val"]:
                state["best_val"] = vl
                model.save_pretrained(run / "best")
                (run / "best" / "best.json").write_text(json.dumps(vrec))
        if state["step"] % a.save_every == 0 or last:
            state["wall_s"] += time.time() - seg_start
            seg_start = time.time()
            save_ckpt(run, f"step_{state['step']:05d}", model, opt, sched, state)
            # keep only the two most recent full checkpoints
            for old in sorted(run.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))[:-2]:
                for f in old.iterdir():
                    f.unlink()
                old.rmdir()

    if not a.probe:
        model.save_pretrained(run / "final")
        print(f"done: {state['step']} steps, wall {state['wall_s'] / 3600:.2f} h, best val {state['best_val']:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
