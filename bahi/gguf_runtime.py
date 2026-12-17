"""Run a GGUF model through a local llama.cpp server (Metal), for the quantized models.

llama-server is started as a child process bound to 127.0.0.1, so nothing leaves the machine. The image goes through the
same `fit_pixels` resize as the PyTorch path and `--image-max-tokens` is set to the same budget, so both runtimes see
the same visual tokens and the same prompt. Only the weights and the runtime differ.

    with LlamaServer("models/gguf/bahi-lora-r16-Q4_K_M.gguf", "models/gguf/mmproj-bahi-F16.gguf") as srv:
        ex = srv.extract(Image.open("invoice.jpg"))
"""

from __future__ import annotations

import base64
import io
import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from PIL import Image

from bahi.model import DEFAULT_MAX_PIXELS, TOKEN_PX, Extraction, fit_pixels
from bahi.schema import PROMPT, extract_json

ROOT = Path(__file__).resolve().parents[1]
SERVER_BIN = ROOT / "third_party/llama.cpp/build/bin/llama-server"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def image_data_url(img: Image.Image) -> str:
    """PNG (lossless) so the resized pixels reach the model unchanged."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_request(img: Image.Image, prompt: str, max_new_tokens: int, json_schema: dict | None = None) -> dict:
    """Same message shape as bahi.model.build_messages: one user turn, image first, then the prompt."""
    req = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_data_url(img)}},
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0.0, "top_k": 1, "seed": 0,  # greedy, like do_sample=False
        "max_tokens": max_new_tokens,
        "cache_prompt": False,  # every invoice pays the full prompt cost, as in the PyTorch path
    }
    if json_schema is not None:  # grammar-constrained decoding: the output can only be JSON of this shape
        req["json_schema"] = json_schema
    return req


def footprint_gb(pid: int) -> float | None:
    """macOS physical footprint of a process in GB (what Activity Monitor calls Memory; includes GPU allocations on
    unified memory). Used for both runtimes so their memory numbers are comparable."""
    try:
        out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_footprint(out)


def parse_footprint(out: str) -> float | None:
    for line in out.splitlines():
        if "phys_footprint:" in line:
            num, unit = line.split("phys_footprint:")[1].split()[:2]
            return float(num) * {"KB": 1e-6, "MB": 1e-3, "GB": 1.0}[unit]
    return None


class LlamaServer:
    def __init__(self, model: str | Path, mmproj: str | Path, *, max_pixels: int = DEFAULT_MAX_PIXELS,
                 ctx: int = 8192, log: str | Path | None = None):
        self.model, self.mmproj, self.max_pixels = Path(model), Path(mmproj), max_pixels
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        max_tokens = max_pixels // (TOKEN_PX * TOKEN_PX)
        self.cmd = [str(SERVER_BIN), "-m", str(self.model), "--mmproj", str(self.mmproj),
                    "--host", "127.0.0.1", "--port", str(self.port), "-ngl", "99", "-c", str(ctx), "-np", "1",
                    "--image-max-tokens", str(max_tokens), "--no-webui",
                    # The default 8 GiB host-RAM prompt cache grew memory ~170 MB per invoice (1.7 -> 10 GB over an eval)
                    # and is never reused here: each invoice is a fresh prompt. Off: memory stays flat at ~1.8 GB.
                    "--cache-ram", "0"]
        self.log_path = Path(log) if log else None
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "LlamaServer":
        out = self.log_path.open("w") if self.log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.cmd, stdout=out, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 180:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        self.load_seconds = time.time() - t0
                        return self
            except OSError:
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server did not become ready in 180 s")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def footprint_gb(self) -> float | None:
        return footprint_gb(self.proc.pid)

    def extract(self, image: Image.Image, *, prompt: str = PROMPT, max_new_tokens: int = 4000,
                json_schema: dict | None = None) -> Extraction:
        img = fit_pixels(image, self.max_pixels)
        body = json.dumps(build_request(img, prompt, max_new_tokens, json_schema)).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read())
        dt = time.perf_counter() - t0
        choice = resp["choices"][0]
        text = choice["message"]["content"] or ""
        usage = resp.get("usage", {})
        return Extraction(text=text, parsed=extract_json(text), seconds=dt,
                          prompt_tokens=int(usage.get("prompt_tokens", 0)),
                          new_tokens=int(usage.get("completion_tokens", 0)), image_size=img.size,
                          truncated=choice.get("finish_reason") == "length")
