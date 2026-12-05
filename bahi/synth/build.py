"""Build the synthetic dataset.

    python -m bahi.synth.build --out data/synth --train 3000 --val 200 --test 300 --test-unseen 150

Layout on disk (one folder per split):
    data/synth/<split>/<id>.jpg
    data/synth/<split>/labels.jsonl   {"id", "image", "template", "capture", "target": {...schema...}}

Each split uses its own seed range, so no invoice content is shared between splits.
The UNSEEN_TEMPLATE never appears in train/val/test; it only appears in test_unseen.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from bahi.schema import canonical
from bahi.synth.augment import degrade, resize_max
from bahi.synth.content import make_invoice
from bahi.synth.render import TEMPLATES, UNSEEN_TEMPLATE, render

SEEN = [t for t in TEMPLATES if t != UNSEEN_TEMPLATE]
SEEN_WEIGHTS = {"classic": 3, "modern": 2, "thermal": 2, "billto": 3, "handwritten": 2}
SPLIT_SEED_BASE = {"train": 0, "val": 10_000_000, "test": 20_000_000, "test_unseen": 30_000_000}
MAX_SIDE = 1600  # stored resolution; the model's processor downsizes further


def make_sample(seed: int, split: str, capture: str | None = None, template: str | None = None):
    rng = random.Random(seed)
    if template is None:
        template = UNSEEN_TEMPLATE if split == "test_unseen" else rng.choices(SEEN, [SEEN_WEIGHTS[t] for t in SEEN])[0]
    # thermal receipts are mostly B2C retail; bill books are mostly small local B2B/B2C
    b2c = {"thermal": 0.7, "handwritten": 0.3}.get(template, 0.12)
    inter = {"thermal": 0.08, "handwritten": 0.2, "service": 0.45}.get(template, 0.35)
    service = {"service": 1.0, "thermal": 0.0}.get(template, 0.08)
    content = make_invoice(rng, b2c_prob=b2c, inter_state_prob=inter, service_only_prob=service)
    page = render(content, template, rng)
    img, mode = degrade(page, rng, capture)
    return resize_max(img, MAX_SIDE), canonical(content.gt), template, mode


def build_split(out: Path, split: str, n: int, start: int = 0) -> None:
    d = out / split
    d.mkdir(parents=True, exist_ok=True)
    labels = d / "labels.jsonl"
    done = set()
    if labels.exists():  # resumable: skip ids already written
        done = {json.loads(l)["id"] for l in labels.read_text().splitlines() if l.strip()}
    with labels.open("a") as f:
        for i in range(start, start + n):
            sid = f"{split}_{i:05d}"
            if sid in done:
                continue
            img, target, template, mode = make_sample(SPLIT_SEED_BASE[split] + i, split)
            img.save(d / f"{sid}.jpg", quality=90)
            f.write(json.dumps({"id": sid, "image": f"{sid}.jpg", "template": template, "capture": mode,
                                "target": target}, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"{split}: {i + 1}/{start + n}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--test-unseen", type=int, default=150)
    a = ap.parse_args()
    out = Path(a.out)
    for split, n in [("val", a.val), ("test", a.test), ("test_unseen", a.test_unseen), ("train", a.train)]:
        if n:
            build_split(out, split, n)
    print("done:", out)


if __name__ == "__main__":
    main()
