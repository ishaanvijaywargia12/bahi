"""Training data path: the model must learn only the answer, and data order must be reproducible."""
import json
from pathlib import Path

import pytest

from bahi.schema import to_target
from bahi.synth.build import make_sample
from bahi.train import encode, epoch_order, latest_ckpt


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor
    try:
        return AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("model files not cached")


@pytest.fixture
def row(tmp_path):
    img, target, _, _ = make_sample(123, "test")
    p = tmp_path / "x.jpg"
    img.save(p)
    return {"id": "x", "path": str(p), "target": target}


def test_only_answer_tokens_are_learned(processor, row):
    b = encode(processor, row, max_pixels=256 * 32 * 32)
    labels = b["labels"][0]
    learned = labels[labels != -100]
    assert processor.tokenizer.decode(learned) == to_target(row["target"]) + "<|im_end|>"
    # every image token is masked
    image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert (labels[b["input_ids"][0] == image_id] == -100).all()
    # masked part is a contiguous prefix
    first = int((labels != -100).nonzero()[0])
    assert (labels[first:] != -100).all()
    if "mm_token_type_ids" in b:
        assert b["mm_token_type_ids"].shape == b["input_ids"].shape


def test_pixel_budget_bounds_visual_tokens(processor, row):
    b = encode(processor, row, max_pixels=256 * 32 * 32)
    t, h, w = b["image_grid_thw"][0].tolist()
    assert t * h * w / 4 <= 256  # 2x2 merge -> one token per 32x32 px


def test_epoch_order_is_deterministic_and_a_permutation():
    a, b = epoch_order(100, 0, 0), epoch_order(100, 0, 0)
    assert a == b and sorted(a) == list(range(100)) and a != epoch_order(100, 1, 0)


def test_latest_checkpoint_needs_trainer_state(tmp_path):
    for s in (25, 50):
        (tmp_path / f"step_{s:05d}").mkdir()
    (tmp_path / "step_00025" / "trainer_state.pt").write_text("x")
    assert latest_ckpt(tmp_path).name == "step_00025"  # step 50 is incomplete (crash mid-save)
