"""Load the VLM (optionally with a LoRA adapter) and run invoice extraction on one image.

PyTorch + Transformers on Apple's MPS backend. Images are resized by us to a fixed pixel
budget (multiples of 32 px: Qwen3-VL uses 16 px patches merged 2x2, so one visual token = 32x32 px),
which keeps the token count, and therefore latency and memory, predictable and identical
across PyTorch and the later quantized runtimes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from PIL import Image

from bahi.schema import PROMPT, extract_json

BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_MAX_PIXELS = 1024 * 32 * 32  # ~1M px -> at most ~1024 visual tokens
TOKEN_PX = 32


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def fit_pixels(img: Image.Image, max_pixels: int = DEFAULT_MAX_PIXELS) -> Image.Image:
    """Resize so w*h <= max_pixels and both sides are multiples of 32 (aspect ratio kept)."""
    img = img.convert("RGB")
    w, h = img.size
    scale = min(1.0, math.sqrt(max_pixels / (w * h)))
    nw = max(TOKEN_PX, int(w * scale) // TOKEN_PX * TOKEN_PX)
    nh = max(TOKEN_PX, int(h * scale) // TOKEN_PX * TOKEN_PX)
    return img.resize((nw, nh), Image.BICUBIC) if (nw, nh) != (w, h) else img


def load(model_id: str = BASE_MODEL, adapter: str | None = None, dtype=torch.bfloat16):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(device())
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).to(device())
    model.eval()
    return model, processor


def build_messages(prompt: str = PROMPT) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]


@dataclass
class Extraction:
    text: str
    parsed: dict | None
    seconds: float
    prompt_tokens: int
    new_tokens: int
    image_size: tuple[int, int]
    truncated: bool = False  # ran out of tokens before finishing


@torch.inference_mode()
def extract(model, processor, image: Image.Image, *, prompt: str = PROMPT, max_pixels: int = DEFAULT_MAX_PIXELS,
            max_new_tokens: int = 1200) -> Extraction:
    img = fit_pixels(image, max_pixels)
    text = processor.apply_chat_template(build_messages(prompt), tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if model.device.type == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    new = out[0, inputs["input_ids"].shape[1]:]
    decoded = processor.decode(new, skip_special_tokens=True)
    return Extraction(text=decoded, parsed=extract_json(decoded), seconds=dt,
                      prompt_tokens=int(inputs["input_ids"].shape[1]), new_tokens=int(new.shape[0]),
                      image_size=img.size)
