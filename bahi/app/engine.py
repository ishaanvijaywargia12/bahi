"""The app's back end without the web layer: a queue of uploaded documents, one worker thread that runs
extract → check → re-ask → flag on each, and user edits that are re-checked (never re-sent to the model).

Everything stays on this machine: page images are written to a session folder under data/app/ (git-ignored) and
deleted by `clear()`. The model is reached only through `extract(image, prompt, json_schema)`, so tests can pass a fake.
"""

from __future__ import annotations

import io
import json
import queue
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps, ImageStat

from bahi import checks
from bahi.review import flags_for, review
from bahi.schema import PROMPT, canonical, extract_json

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


class UnsupportedFile(ValueError):
    pass


def load_first_page(filename: str, data: bytes) -> tuple[Image.Image, int]:
    """Return (first page as an upright RGB image, number of pages). PDFs are rendered at 200 dpi."""
    ext = Path(filename).suffix.lower()
    if len(data) > MAX_UPLOAD_BYTES:
        raise UnsupportedFile(f"{filename}: larger than {MAX_UPLOAD_BYTES // 2**20} MB")
    if ext == ".pdf" or data[:5] == b"%PDF-":
        import pypdfium2 as pdfium

        try:
            pdf = pdfium.PdfDocument(data)
        except pdfium.PdfiumError as e:
            raise UnsupportedFile(f"{filename}: not a readable PDF ({e})") from e
        n = len(pdf)
        if n == 0:
            raise UnsupportedFile(f"{filename}: PDF has no pages")
        img = pdf[0].render(scale=200 / 72).to_pil().convert("RGB")
        pdf.close()
        return img, n
    if ext in {".heic", ".heif"}:
        raise UnsupportedFile(f"{filename}: HEIC isn't supported yet; export the photo as JPEG")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Image.DecompressionBombError as e:
        raise UnsupportedFile(f"{filename}: too many pixels; export it at a lower resolution") from e
    except Exception as e:
        raise UnsupportedFile(f"{filename}: not an image or PDF") from e
    # Phone photos are often stored sideways with an EXIF rotation tag: apply it so the model sees the page upright.
    return ImageOps.exif_transpose(img).convert("RGB"), 1


def is_blank(img: Image.Image) -> bool:
    """True for a page with nothing on it. The model doesn't say so: given a white page, it invents an invoice."""
    if min(img.size) < 50:
        return True
    return ImageStat.Stat(img.convert("L").resize((256, 256), Image.BOX)).stddev[0] < 1.0


@dataclass
class Doc:
    id: str
    filename: str
    pages: int = 1
    status: str = "queued"          # queued | reading | done | error
    error: str = ""
    pred: dict | None = None        # current values (model's, or the user's after an edit)
    first_pred: dict | None = None  # the model's first answer, kept for transparency
    flags: dict[str, list[str]] = field(default_factory=dict)
    reasked: list[str] = field(default_factory=list)
    reask_accepted: bool = False
    edited: bool = False            # the user changed values
    reviewed: bool = False          # the user marked it checked
    seconds: float = 0.0
    added: float = field(default_factory=time.time)

    def public(self) -> dict:
        d = asdict(self)
        d["warnings"] = [f"This PDF has {self.pages} pages; only page 1 was read."] if self.pages > 1 else []
        return d


class Engine:
    def __init__(self, extract: Callable, root: str | Path = "data/app", today: Callable[[], date] = date.today):
        self.extract = extract
        self.today = today
        # Page images from earlier runs are deleted at start. Normally `close()` removes them, but if the app was
        # killed (power cut, kill -9) it never got the chance, and invoice images must not pile up on disk.
        for old in Path(root).glob("session-*"):
            shutil.rmtree(old, ignore_errors=True)
        self.dir = Path(root) / time.strftime("session-%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.docs: dict[str, Doc] = {}
        self.lock = threading.Lock()
        self.q: queue.Queue[str | None] = queue.Queue()
        self.worker = threading.Thread(target=self._run, daemon=True, name="bahi-worker")
        self.worker.start()

    # ---- uploads and the worker ----
    def add(self, filename: str, data: bytes) -> Doc:
        doc = Doc(id=uuid.uuid4().hex[:12], filename=Path(filename).name or "upload")
        try:
            img, doc.pages = load_first_page(filename, data)
            if is_blank(img):
                raise UnsupportedFile(f"{doc.filename}: the page looks blank")
            img.save(self.image_path(doc.id), format="PNG")
        except UnsupportedFile as e:
            doc.status, doc.error = "error", str(e)
        with self.lock:
            self.docs[doc.id] = doc
        if doc.status == "queued":
            self.q.put(doc.id)
        return doc

    def image_path(self, doc_id: str) -> Path:
        return self.dir / f"{doc_id}.png"

    def _run(self) -> None:
        while (doc_id := self.q.get()) is not None:
            with self.lock:
                doc = self.docs.get(doc_id)
                if doc is None:  # deleted while queued
                    continue
                doc.status = "reading"
            try:
                img = Image.open(self.image_path(doc_id))
                t0 = time.perf_counter()
                ex = self.extract(img, PROMPT, None)
                if getattr(ex, "truncated", False):
                    raise ValueError("it has more line items than the model can write out")
                first = extract_json(ex.text)
                first = canonical(first) if first else None
                r = review(img, first, self.extract, today=self.today())
                with self.lock:
                    doc.pred = canonical(r.pred) if r.pred else None
                    doc.first_pred, doc.flags = first, r.flags
                    doc.reasked, doc.reask_accepted = r.reasked, r.accepted
                    doc.seconds = time.perf_counter() - t0
                    doc.status = "done"
            except Exception as e:  # one bad page must not stop the queue
                with self.lock:
                    doc.status, doc.error = "error", f"Could not read this page: {e}"

    def wait_idle(self, timeout: float = 60) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                if not any(d.status in ("queued", "reading") for d in self.docs.values()):
                    return
            time.sleep(0.05)
        raise TimeoutError

    # ---- user actions ----
    def list(self) -> list[Doc]:
        with self.lock:
            return sorted(self.docs.values(), key=lambda d: d.added)

    def get(self, doc_id: str) -> Doc | None:
        with self.lock:
            return self.docs.get(doc_id)

    def update(self, doc_id: str, values: dict, reviewed: bool | None = None) -> Doc:
        """Save the user's values and re-run the checks on them (no model call). Flags now show only what the checks
        still find wrong: the user has looked at the fields, so 'changed on re-ask' notes are dropped."""
        with self.lock:
            doc = self.docs[doc_id]
            if doc.status != "done":
                raise ValueError("This document hasn't been read yet")
            new = canonical(values)
            if new != doc.pred:
                doc.pred, doc.edited = new, True
            doc.flags = flags_for(checks.failures(doc.pred, self.today()))
            if reviewed is not None:
                doc.reviewed = reviewed
            return doc

    def delete(self, doc_id: str) -> None:
        with self.lock:
            self.docs.pop(doc_id, None)
        self.image_path(doc_id).unlink(missing_ok=True)

    def clear(self) -> None:
        """Forget everything and delete the session's page images from disk."""
        with self.lock:
            self.docs.clear()
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self.q.put(None)
        shutil.rmtree(self.dir, ignore_errors=True)

    def snapshot(self) -> str:
        return json.dumps([d.public() for d in self.list()], ensure_ascii=False)
