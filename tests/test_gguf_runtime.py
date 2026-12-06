import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from bahi import gguf_runtime as G
from bahi.model import DEFAULT_MAX_PIXELS, build_messages
from bahi.schema import PROMPT


def test_image_is_sent_losslessly():
    img = Image.new("RGB", (64, 32))
    img.putpixel((3, 5), (12, 200, 99))
    url = G.image_data_url(img)
    assert url.startswith("data:image/png;base64,")
    back = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert back.size == (64, 32) and back.getpixel((3, 5)) == (12, 200, 99)


def test_request_matches_pytorch_message_shape_and_is_greedy():
    req = G.build_request(Image.new("RGB", (32, 32)), PROMPT, 1200)
    content = req["messages"][0]["content"]
    hf = build_messages()[0]["content"]
    assert [c["type"] for c in content] == ["image_url", "text"] and [c["type"] for c in hf] == ["image", "text"]
    assert content[1]["text"] == hf[1]["text"] == PROMPT
    assert req["temperature"] == 0 and req["top_k"] == 1 and req["max_tokens"] == 1200
    assert req["cache_prompt"] is False
    json.dumps(req)  # serialisable


def test_server_is_local_only_and_uses_same_visual_token_budget():
    s = G.LlamaServer("m.gguf", "p.gguf")
    cmd = s.cmd
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert int(cmd[cmd.index("--image-max-tokens") + 1]) == DEFAULT_MAX_PIXELS // (32 * 32) == 1024
    assert s.url.startswith("http://127.0.0.1:")
    assert cmd[cmd.index("--cache-ram") + 1] == "0"  # no unbounded prompt cache in RAM


MODEL = Path("models/gguf/bahi-lora-r16-Q4_K_M.gguf")
MMPROJ = Path("models/gguf/mmproj-bahi-F16.gguf")
SAMPLE = Path("docs/gallery")


@pytest.mark.skipif(not (G.SERVER_BIN.exists() and MODEL.exists() and MMPROJ.exists()),
                    reason="needs the built llama.cpp and the quantized model (make quantize)")
def test_quantized_model_returns_parseable_json_end_to_end():
    img = next(p for p in sorted(SAMPLE.glob("*.jpg")) if "contact" not in p.name)
    with G.LlamaServer(MODEL, MMPROJ) as srv:
        ex = srv.extract(Image.open(img))
    assert ex.parsed is not None and "items" in ex.parsed


def test_parse_footprint_units():
    assert G.parse_footprint("x\n  phys_footprint: 1885 MB\n") == pytest.approx(1.885)
    assert G.parse_footprint("phys_footprint: 5.2 GB") == pytest.approx(5.2)
    assert G.parse_footprint("nothing") is None
