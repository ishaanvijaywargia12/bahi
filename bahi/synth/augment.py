"""Make a clean rendered page look like a scan or a phone photo.

Three capture modes, picked per sample:
  clean  digital PDF export (no degradation)
  scan   flatbed/feeder scan: small rotation, grey cast, noise, JPEG
  photo  phone photo on a desk: perspective, uneven light, shadow, blur, colour cast, JPEG
Only pixels change; the ground truth stays exact.
"""

from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

MODES = ["clean", "scan", "photo"]
MODE_WEIGHTS = [0.2, 0.35, 0.45]


def _perspective_coeffs(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> list[float]:
    """Coefficients for PIL's PERSPECTIVE transform mapping output (dst) pixels back to input (src)."""
    a = []
    for (x, y), (u, v) in zip(dst, src):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    b = np.array([c for pt in src for c in pt], dtype=float)
    return np.linalg.solve(np.array(a, dtype=float), b).tolist()


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _noise(img: Image.Image, rng: random.Random, sigma: float) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    nrng = np.random.default_rng(rng.randrange(2**32))
    arr += nrng.normal(0, sigma, arr.shape[:2])[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _lighting(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    """Smooth brightness gradient from a random direction plus a vignette."""
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    g = (np.cos(ang) * xx / w + np.sin(ang) * yy / h)
    g = (g - g.min()) / (np.ptp(g) + 1e-6)
    vign = ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2)
    factor = 1 - strength * g - 0.35 * strength * vign / vign.max()
    arr = np.asarray(img).astype(np.float32) * factor[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _shadow(img: Image.Image, rng: random.Random) -> Image.Image:
    """A soft polygonal shadow, like a hand or phone over the page."""
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    edge = rng.choice(["left", "right", "top", "bottom"])
    depth = rng.uniform(0.1, 0.35)
    if edge == "left":
        pts = [(0, rng.uniform(0, h * .4)), (w * depth, rng.uniform(0, h)), (w * depth * .6, h), (0, h)]
    elif edge == "right":
        pts = [(w, 0), (w * (1 - depth), rng.uniform(0, h * .5)), (w * (1 - depth * .7), h), (w, h)]
    elif edge == "top":
        pts = [(0, 0), (w, 0), (w, h * depth * rng.uniform(.5, 1)), (0, h * depth)]
    else:
        pts = [(0, h), (w, h), (w, h * (1 - depth)), (rng.uniform(0, w), h * (1 - depth * .5))]
    d.polygon(pts, fill=int(rng.uniform(50, 110)))
    mask = mask.filter(ImageFilter.GaussianBlur(rng.uniform(25, 70)))
    dark = Image.new("RGB", (w, h), (0, 0, 0))
    return Image.composite(dark, img, mask)


def scan(img: Image.Image, rng: random.Random) -> Image.Image:
    bg = (rng.randint(235, 255),) * 3
    img = img.rotate(rng.uniform(-1.8, 1.8), resample=Image.BICUBIC, expand=True, fillcolor=bg)
    if rng.random() < 0.5:
        img = img.convert("L").convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.25))
    img = _noise(img, rng, rng.uniform(2, 8))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    return _jpeg(img, rng.randint(55, 90))


def photo(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    pad = int(max(w, h) * rng.uniform(0.04, 0.14))
    desk = rng.choice([(120, 85, 55), (160, 125, 90), (70, 70, 75), (200, 200, 195), (95, 60, 40), (40, 45, 50),
                       (180, 170, 150)])
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), desk)
    canvas = _noise(canvas, rng, 6)
    canvas.paste(img, (pad, pad))
    cw, ch = canvas.size
    # random perspective: move each page corner inward/outward a little
    j = lambda s: rng.uniform(-s, s)  # noqa: E731
    k = 0.06
    src = [(pad + j(w * k), pad + j(h * k * .7)), (pad + w + j(w * k), pad + j(h * k * .7)),
           (pad + w + j(w * k), pad + h + j(h * k * .7)), (pad + j(w * k), pad + h + j(h * k * .7))]
    dst = [(pad, pad), (pad + w, pad), (pad + w, pad + h), (pad, pad + h)]
    coeffs = _perspective_coeffs(dst, src)
    canvas = canvas.transform((cw, ch), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=desk)
    canvas = canvas.rotate(rng.uniform(-4, 4), resample=Image.BICUBIC, expand=False, fillcolor=desk)
    canvas = _lighting(canvas, rng, rng.uniform(0.1, 0.45))
    if rng.random() < 0.5:
        canvas = _shadow(canvas, rng)
    # colour cast (warm indoor light / cool daylight)
    cast = np.array([rng.uniform(0.9, 1.08), rng.uniform(0.92, 1.04), rng.uniform(0.82, 1.06)], dtype=np.float32)
    arr = np.asarray(canvas).astype(np.float32) * cast
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.7:
        canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.6)))
    canvas = _noise(canvas, rng, rng.uniform(2, 7))
    # phones often crop a bit tighter than the page
    if rng.random() < 0.5:
        c = int(pad * rng.uniform(0.3, 0.9))
        canvas = canvas.crop((c, c, cw - c, ch - c))
    return _jpeg(canvas, rng.randint(50, 88))


def degrade(img: Image.Image, rng: random.Random, mode: str | None = None) -> tuple[Image.Image, str]:
    mode = mode or rng.choices(MODES, MODE_WEIGHTS)[0]
    if mode == "scan":
        img = scan(img, rng)
    elif mode == "photo":
        img = photo(img, rng)
    return img, mode


def resize_max(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    s = max_side / max(w, h)
    return img if s >= 1 else img.resize((round(w * s), round(h * s)), Image.LANCZOS)
