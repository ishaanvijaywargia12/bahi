"""Sample gallery: every template x capture mode, plus the ground truth of each.

    python scripts/gallery.py          -> docs/gallery/*.jpg, docs/gallery/contact_sheet.jpg
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bahi.synth.augment import MODES  # noqa: E402
from bahi.synth.build import make_sample  # noqa: E402
from bahi.synth.render import TEMPLATES  # noqa: E402

out = Path("docs/gallery")
out.mkdir(parents=True, exist_ok=True)
thumbs = []
for ti, t in enumerate(TEMPLATES):
    row = []
    for mi, m in enumerate(MODES):
        img, target, _, _ = make_sample(900_000 + ti * 10 + mi, "gallery", capture=m, template=t)
        name = f"{t}_{m}"
        img.save(out / f"{name}.jpg", quality=85)
        (out / f"{name}.json").write_text(json.dumps(target, indent=1, ensure_ascii=False))
        th = img.copy(); th.thumbnail((420, 600))
        cell = Image.new("RGB", (430, 640), (255, 255, 255)); cell.paste(th, (5, 30))
        ImageDraw.Draw(cell).text((8, 8), name, fill=(0, 0, 0))
        row.append(cell)
    thumbs.append(row)
sheet = Image.new("RGB", (430 * len(MODES), 640 * len(TEMPLATES)), (255, 255, 255))
for r, row in enumerate(thumbs):
    for c, cell in enumerate(row):
        sheet.paste(cell, (c * 430, r * 640))
sheet.save(out / "contact_sheet.jpg", quality=80)
print("wrote", out)
