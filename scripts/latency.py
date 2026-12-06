"""Latency, memory and size of every model variant, measured back to back in one sitting on the same invoices.

    python scripts/latency.py --n 10

Accuracy comes from scripts/evaluate.py. Latency is measured separately because it depends on what else the Mac is
doing: running all variants together, in the same conditions, is the only fair comparison. The machine's memory state
is recorded alongside the numbers. Writes runs/latency/latency.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

GG = Path("models/gguf")
MMPROJ = GG / "mmproj-bahi-F16.gguf"
VARIANTS = [
    ("base (PyTorch MPS, bf16)", "hf", "Qwen/Qwen3-VL-2B-Instruct"),
    ("LoRA merged (PyTorch MPS, bf16)", "hf", "models/lora-r16-merged"),
    ("LoRA GGUF BF16 (llama.cpp Metal)", "gguf", GG / "bahi-lora-r16-BF16.gguf"),
    ("LoRA GGUF Q8_0 (llama.cpp Metal)", "gguf", GG / "bahi-lora-r16-Q8_0.gguf"),
    ("LoRA GGUF Q4_K_M (llama.cpp Metal)", "gguf", GG / "bahi-lora-r16-Q4_K_M.gguf"),
]


def machine_state() -> dict:
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    free = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return {"swap": swap, "memory": free, "time": datetime.now().isoformat(timespec="seconds")}


def disk_gb(kind: str, ref) -> float:
    if kind == "gguf":
        return (Path(ref).stat().st_size + MMPROJ.stat().st_size) / 1e9
    p = Path(ref)
    if not p.exists():  # HF hub id: look in the cache
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(str(ref), local_files_only=True))
    return sum(f.stat().st_size for f in p.glob("*.safetensors")) / 1e9


def run_variant(kind: str, ref, imgs: list[Image.Image]) -> dict:
    t0 = time.time()
    if kind == "hf":
        import torch
        from bahi import model as M
        model, proc = M.load(str(ref))
        load = time.time() - t0
        ex = lambda im: M.extract(model, proc, im)  # noqa: E731
        import os
        from bahi.gguf_runtime import footprint_gb
        mem = lambda: footprint_gb(os.getpid())  # noqa: E731
        ex(imgs[0])  # warm-up (compiles Metal kernels), not timed
        res = [ex(im) for im in imgs]
        peak = mem()
        del model
        gc.collect()
        torch.mps.empty_cache()
    else:
        from bahi.gguf_runtime import LlamaServer
        srv = LlamaServer(ref, MMPROJ)
        # Load weights into memory instead of memory-mapping them: mapped file pages are not counted in the process
        # footprint, which would make llama.cpp look like it needs ~1.8 GB whatever the model size.
        srv.cmd += ["--load-mode", "none"]
        with srv:
            load = time.time() - t0
            srv.extract(imgs[0])
            res = [srv.extract(im) for im in imgs]
            peak = srv.footprint_gb()
    secs = [r.seconds for r in res]
    return {"load_s": load, "s_per_page_mean": statistics.mean(secs), "s_per_page_median": statistics.median(secs),
            "decode_tok_s": sum(r.new_tokens for r in res) / sum(secs), "peak_mem_gb": peak,
            "new_tokens_mean": statistics.mean(r.new_tokens for r in res), "disk_gb": disk_gb(kind, ref)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    rows = sorted((json.loads(l) for l in open(f"data/synth/{a.split}/labels.jsonl")), key=lambda r: r["id"])[: a.n]
    imgs = [Image.open(f"data/synth/{a.split}/{r['image']}") for r in rows]
    out = {"n": a.n, "split": a.split, "ids": [r["id"] for r in rows], "before": machine_state(), "variants": {}}
    for label, kind, ref in VARIANTS:
        r = run_variant(kind, ref, imgs)
        out["variants"][label] = r
        print(f"{label:38s} {r['s_per_page_mean']:5.1f} s/page  {r['decode_tok_s']:5.1f} tok/s  "
              f"mem {r['peak_mem_gb'] or 0:.2f} GB  disk {r['disk_gb']:.2f} GB  load {r['load_s']:.1f}s", flush=True)
    out["after"] = machine_state()
    Path("runs/latency").mkdir(parents=True, exist_ok=True)
    Path("runs/latency/latency.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"before": out["before"], "after": out["after"]}, indent=1))


if __name__ == "__main__":
    main()
