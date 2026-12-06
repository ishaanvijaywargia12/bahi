"""Fold a LoRA adapter into the base weights and save a plain Hugging Face model.

    python scripts/merge.py --adapter runs/lora-r16/best --out models/lora-r16-merged

Why merge: llama.cpp quantizes one set of weights, and an un-merged PEFT adapter also costs ~30 % decode speed
(measured in RESULTS.md, M3). W' = W + (alpha / r) * B @ A is exact, so the merged model gives the same outputs.
Merging is done on the CPU in bf16 so it doesn't compete with anything on the GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="runs/lora-r16/best")
    ap.add_argument("--out", default="models/lora-r16-merged")
    ap.add_argument("--base", default=None)
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from bahi.model import BASE_MODEL

    base_id = a.base or BASE_MODEL
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoProcessor.from_pretrained(base_id).save_pretrained(out)
    size = sum(p.stat().st_size for p in out.glob("*.safetensors"))
    (out / "bahi_merge.json").write_text(json.dumps({"base": base_id, "adapter": a.adapter}, indent=1))
    print(f"merged {a.adapter} into {base_id} -> {out} ({size / 1e9:.2f} GB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
