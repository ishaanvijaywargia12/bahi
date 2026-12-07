"""Redaction tool for the real-photo test set (M7).

    python -m bahi.tools.redact            # http://127.0.0.1:8001 : open a photo, draw boxes, save

Real invoices carry real businesses' names and GSTINs. Before a photo joins the test set, every such value is covered:
- "replace" boxes paint over a value and print a fake one in its place (a checksum-valid GSTIN with the same state
  code, an invented company name, a made-up invoice number). The label then holds the fake value, so the field can still
  be scored and the GST checks still work (the state code decides CGST/SGST vs IGST, so it is kept).
- "black" boxes cover anything else (address, phone, bank details, signature, QR code). If a black box covers a field
  the model is asked for, that field is left out of scoring for this invoice (`ignore` in its label).

Only the redacted image is written, as a PNG built from pixel data, so no EXIF (GPS, camera, time) survives.
The original photo is read in memory and never saved. Output goes to data/real/real/ (git-ignored):
    <id>.png                 redacted page
    redactions/<id>.json     the boxes (with the fake text, never the original text)
    drafts/<id>.json         a label to complete by hand; `scripts/real_set.py` checks drafts and builds labels.jsonl
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
from fastapi import File, Form, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageDraw, ImageFont

from bahi.app.engine import UnsupportedFile, load_first_page
from bahi.gstin import STATES, random_gstin
from bahi.schema import HEADER_FIELDS, ITEM_FIELDS, TOTAL_FIELDS
from bahi.synth.content import company_name, invoice_number

STATIC = Path(__file__).parent / "static"
OUT = Path("data/real/real")
MAX_SIDE = 3000  # longest side of the saved page; the model sees at most ~1M pixels anyway
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
# Fields that identify a business. The label check refuses these unless they were replaced or blacked out.
IDENTIFYING = ("seller_name", "seller_gstin", "buyer_name", "buyer_gstin", "invoice_number")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    mode: str = "black"  # black | replace
    field: str | None = None  # schema field the box covers, if any
    text: str | None = None  # replacement text (mode "replace")

    @classmethod
    def parse(cls, d: dict, size: tuple[int, int]) -> "Box":
        b = cls(int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"]), d.get("mode", "black"),
                d.get("field") or None, (d.get("text") or "").strip() or None)
        if b.mode not in ("black", "replace"):
            raise ValueError(f"unknown box mode {b.mode!r}")
        if b.field is not None and b.field not in HEADER_FIELDS:
            raise ValueError(f"unknown field {b.field!r}")
        if b.mode == "replace" and not b.text:
            raise ValueError("a replace box needs replacement text")
        W, H = size  # clamp to the image
        b.x, b.y = max(0, min(b.x, W - 1)), max(0, min(b.y, H - 1))
        b.w, b.h = max(1, min(b.w, W - b.x)), max(1, min(b.h, H - b.y))
        return b


def background_and_ink(arr: np.ndarray, b: Box) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Paper colour = median of a thin ring just outside the box; ink = median of the darkest 5 % inside it."""
    H, W = arr.shape[:2]
    pad = 3
    x0, y0, x1, y1 = max(0, b.x - pad), max(0, b.y - pad), min(W, b.x + b.w + pad), min(H, b.y + b.h + pad)
    outer = arr[y0:y1, x0:x1].reshape(-1, 3)
    mask = np.ones((y1 - y0, x1 - x0), bool)
    mask[b.y - y0: b.y - y0 + b.h, b.x - x0: b.x - x0 + b.w] = False
    ring = arr[y0:y1, x0:x1][mask] if mask.any() else outer
    bg = np.median(ring, axis=0)
    inside = arr[b.y: b.y + b.h, b.x: b.x + b.w].reshape(-1, 3)
    lum = inside.mean(axis=1)
    dark = inside[lum <= np.percentile(lum, 5)]
    ink = np.median(dark, axis=0) if len(dark) else np.zeros(3)
    if abs(float(bg.mean()) - float(ink.mean())) < 60:  # no clear print in the box: use near-black
        ink = np.array([30, 30, 30])
    return tuple(int(v) for v in bg), tuple(int(v) for v in ink)


def fit_font(text: str, w: int, h: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(6, int(h * 0.8))
    while True:
        try:
            font = ImageFont.truetype(FONT, size)
        except OSError:
            font = ImageFont.load_default(size)
        if size <= 6 or font.getlength(text) <= w * 0.97:
            return font
        size -= 1


def apply(img: Image.Image, boxes: list[Box]) -> Image.Image:
    """Return a new RGB image with every box covered. Pixel data only: no metadata is carried over."""
    out = Image.new("RGB", img.size)
    out.paste(img.convert("RGB"))
    arr = np.asarray(out).copy()
    draw = ImageDraw.Draw(out)
    for b in boxes:
        rect = (b.x, b.y, b.x + b.w - 1, b.y + b.h - 1)
        if b.mode == "black":
            draw.rectangle(rect, fill=(0, 0, 0))
            continue
        bg, ink = background_and_ink(arr, b)
        draw.rectangle(rect, fill=bg)
        font = fit_font(b.text, b.w, b.h)
        draw.text((b.x + 1, b.y + b.h / 2), b.text, fill=ink, font=font, anchor="lm")
    if max(out.size) > MAX_SIDE:
        s = MAX_SIDE / max(out.size)
        out = out.resize((round(out.width * s), round(out.height * s)), Image.LANCZOS)
    return out


def fake_value(field: str, rng: random.Random, state: str | None = None) -> str:
    if field in ("seller_gstin", "buyer_gstin"):
        if state not in STATES:
            raise ValueError("a fake GSTIN needs the real one's 2-digit state code (first two characters)")
        return random_gstin(rng, state)
    if field in ("seller_name", "buyer_name"):
        return company_name(rng)
    if field == "invoice_number":
        return invoice_number(rng, date.today())
    raise ValueError(f"no fake generator for {field!r}")


def empty_target() -> dict:
    t = {f: None for f in HEADER_FIELDS + TOTAL_FIELDS}
    t["items"] = [{f: None for f in ITEM_FIELDS}]
    return t


def draft_for(doc_id: str, capture: str, boxes: list[Box], old: dict | None = None) -> dict:
    """Label draft: replaced values pre-filled (they are the truth now), black-boxed schema fields ignored.
    Re-saving a photo keeps whatever was already typed into the old draft."""
    replaced = {b.field: b.text for b in boxes if b.mode == "replace" and b.field}
    ignore = sorted({b.field for b in boxes if b.mode == "black" and b.field} - set(replaced))
    target = (old or {}).get("target") or empty_target()
    for f in ignore:
        target[f] = None
    target.update(replaced)
    return {"id": doc_id, "image": f"{doc_id}.png", "template": "real", "capture": capture,
            "done": bool((old or {}).get("done")), "ignore": ignore, "replaced": replaced,
            "notes": (old or {}).get("notes", ""), "target": target}


def save(doc_id: str, capture: str, img: Image.Image, boxes: list[Box], out: Path = OUT) -> dict:
    if not ID_RE.match(doc_id):
        raise ValueError("id: lowercase letters, digits, - and _ only")
    if capture not in ("photo", "scan"):
        raise ValueError("capture must be photo or scan")
    for d in ("redactions", "drafts"):
        (out / d).mkdir(parents=True, exist_ok=True)
    apply(img, boxes).save(out / f"{doc_id}.png", optimize=True)
    (out / "redactions" / f"{doc_id}.json").write_text(json.dumps(
        {"id": doc_id, "size": list(img.size), "boxes": [asdict(b) for b in boxes]}, indent=1, ensure_ascii=False))
    dp = out / "drafts" / f"{doc_id}.json"
    old = json.loads(dp.read_text()) if dp.exists() else None
    draft = draft_for(doc_id, capture, boxes, old)
    dp.write_text(json.dumps(draft, indent=1, ensure_ascii=False))
    return draft


def create_app(out: Path = OUT):
    from bahi.app.server import hardened_app

    app = hardened_app("Bahi redaction")
    rng = random.Random()

    def read(filename: str, data: bytes, boxes_json: str) -> tuple[Image.Image, list[Box]]:
        try:
            img, _ = load_first_page(filename, data)
            boxes = [Box.parse(d, img.size) for d in json.loads(boxes_json)]
        except (UnsupportedFile, ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e)) from e
        return img, boxes

    @app.get("/")
    def index():
        return FileResponse(STATIC / "redact.html")

    @app.get("/api/info")
    def info():
        saved = sorted(p.stem for p in out.glob("*.png")) if out.exists() else []
        return {"out": str(out), "saved": saved, "fields": list(IDENTIFYING), "all_fields": HEADER_FIELDS}

    @app.get("/api/fake")
    def fake(field: str, state: str | None = None):
        try:
            return {"text": fake_value(field, rng, state)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/preview")
    async def preview(file: bytes = File(...), filename: str = Form("upload"), boxes: str = Form("[]")):
        img, bx = read(filename, file, boxes)
        buf = io.BytesIO()
        apply(img, bx).save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.post("/api/save")
    async def save_route(file: bytes = File(...), filename: str = Form("upload"), boxes: str = Form("[]"),
                         id: str = Form(...), capture: str = Form("photo")):
        img, bx = read(filename, file, boxes)
        try:
            return save(id, capture, img, bx, out)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()
    import uvicorn

    print(f"Redaction tool at http://127.0.0.1:{a.port}  (saves to {OUT}/)", flush=True)
    uvicorn.run(create_app(), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
