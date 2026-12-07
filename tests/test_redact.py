import io
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from bahi import gstin
from bahi.metrics import Scorer
from bahi.tools import redact as R

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import real_set  # noqa: E402

H = {"X-Bahi": "1"}


def page(text="ACME TRADERS 27ABCDE1234F1Z5", exif=True) -> bytes:
    img = Image.new("RGB", (600, 300), (245, 240, 230))
    d = ImageDraw.Draw(img)
    d.text((20, 40), text, fill=(20, 20, 20))
    buf = io.BytesIO()
    if exif:
        ex = Image.Exif()
        ex[0x010F] = "PhoneMaker"  # Make
        ex[0x0132] = "2026:12:01 10:00:00"  # DateTime
        img.save(buf, "JPEG", exif=ex.tobytes())
    else:
        img.save(buf, "PNG")
    return buf.getvalue()


def test_box_parse_clamps_and_validates():
    b = R.Box.parse({"x": -5, "y": 10, "w": 1000, "h": 20}, (600, 300))
    assert (b.x, b.y, b.w, b.h) == (0, 10, 600, 20)
    with pytest.raises(ValueError):
        R.Box.parse({"x": 0, "y": 0, "w": 5, "h": 5, "mode": "blur"}, (600, 300))
    with pytest.raises(ValueError):
        R.Box.parse({"x": 0, "y": 0, "w": 5, "h": 5, "mode": "replace"}, (600, 300))  # no text
    with pytest.raises(ValueError):
        R.Box.parse({"x": 0, "y": 0, "w": 5, "h": 5, "field": "not_a_field"}, (600, 300))


def test_black_box_removes_every_original_pixel():
    img = Image.open(io.BytesIO(page()))
    out = R.apply(img, [R.Box(10, 30, 300, 30)])
    a = np.asarray(out)
    assert (a[30:60, 10:310] == 0).all()
    assert (a[100:, :] == np.asarray(img.convert("RGB"))[100:, :]).all()  # rest untouched


def test_replace_box_prints_new_text_on_paper_colour():
    img = Image.open(io.BytesIO(page(exif=False)))
    out = np.asarray(R.apply(img, [R.Box(10, 30, 300, 30, "replace", "seller_name", "Fake Name Pvt Ltd")]))
    region = out[30:60, 10:310].reshape(-1, 3)
    paper = np.array([245, 240, 230])
    assert (np.abs(region - paper).sum(axis=1) < 10).mean() > 0.6  # mostly paper colour, not black
    assert region.mean(axis=1).min() < 100  # some dark ink was printed


def test_saved_png_has_no_metadata(tmp_path):
    src = page()
    assert Image.open(io.BytesIO(src)).getexif().get(0x010F) == "PhoneMaker"  # the source carries EXIF
    img, _ = R.load_first_page("p.jpg", src)
    R.save("r001", "photo", img, [R.Box(10, 30, 300, 30)], tmp_path)
    saved = Image.open(tmp_path / "r001.png")
    assert not saved.getexif()
    assert not {k for k in saved.info if k not in ("dpi",)}


def test_large_photo_is_downscaled():
    out = R.apply(Image.new("RGB", (4000, 3000), "white"), [])
    assert max(out.size) == R.MAX_SIDE


def test_fake_gstin_keeps_state_and_is_valid():
    rng = random.Random(0)
    for _ in range(20):
        g = R.fake_value("seller_gstin", rng, "27")
        assert g[:2] == "27" and gstin.is_valid(g)
    with pytest.raises(ValueError):
        R.fake_value("buyer_gstin", rng, None)
    assert R.fake_value("seller_name", rng)
    with pytest.raises(ValueError):
        R.fake_value("grand_total", rng)


def test_draft_prefills_replaced_ignores_blacked_and_keeps_typed_values():
    boxes = [R.Box(0, 0, 5, 5, "replace", "seller_gstin", "27AAAAA0000A1Z5"),
             R.Box(0, 0, 5, 5, "black", "buyer_name"), R.Box(0, 0, 5, 5, "black")]
    d = R.draft_for("r001", "photo", boxes)
    assert d["target"]["seller_gstin"] == "27AAAAA0000A1Z5"
    assert d["ignore"] == ["buyer_name"] and d["done"] is False
    d["target"]["grand_total"] = 118.0
    d["done"] = True
    d2 = R.draft_for("r001", "scan", boxes, d)
    assert d2["target"]["grand_total"] == 118.0 and d2["done"] and d2["capture"] == "scan"


def test_save_rejects_bad_ids(tmp_path):
    img = Image.new("RGB", (50, 50))
    for bad in ("../x", "A1", "", "a/b"):
        with pytest.raises(ValueError):
            R.save(bad, "photo", img, [], tmp_path)


def good_draft(tmp_path, **over):
    rng = random.Random(1)
    sg, bg = gstin.random_gstin(rng, "27"), gstin.random_gstin(rng, "27")
    t = R.empty_target()
    t.update({"seller_name": "Fake One", "seller_gstin": sg, "buyer_gstin": bg, "invoice_number": "F-1",
              "invoice_date": "2026-11-02", "place_of_supply": "27",
              "items": [{"description": "Thing", "hsn": "8517", "qty": 2, "rate": 50.0, "gst_rate": 18.0,
                         "taxable_value": 100.0}],
              "taxable_total": 100.0, "cgst": 9.0, "sgst": 9.0, "igst": 0.0, "round_off": 0.0, "grand_total": 118.0})
    (tmp_path / "r001.png").write_bytes(b"x")
    d = {"id": "r001", "image": "r001.png", "template": "real", "capture": "photo", "done": True,
         "ignore": ["buyer_name"], "notes": "",
         "replaced": {"seller_name": "Fake One", "seller_gstin": sg, "buyer_gstin": bg, "invoice_number": "F-1"},
         "target": t}
    d.update(over)
    return d


def test_label_check_passes_a_clean_draft(tmp_path):
    errors, warnings = real_set.problems(good_draft(tmp_path), tmp_path)
    assert errors == [] and warnings == []


def test_label_check_refuses_unredacted_identity(tmp_path):
    d = good_draft(tmp_path)
    d["target"]["buyer_name"] = "Real Shop"  # typed in although the box was black
    d["ignore"] = []
    errors, _ = real_set.problems(d, tmp_path)
    assert any("buyer_name" in e for e in errors)


def test_label_check_flags_missing_and_gst_failures(tmp_path):
    d = good_draft(tmp_path)
    d["target"]["grand_total"] = None
    errors, _ = real_set.problems(d, tmp_path)
    assert any("grand_total is missing" in e for e in errors)
    d = good_draft(tmp_path)
    d["target"]["cgst"] = 19.0  # typo
    errors, warnings = real_set.problems(d, tmp_path)
    assert not errors and warnings


def test_scorer_skips_ignored_fields():
    t = {"seller_name": "A", "items": [], "grand_total": 1.0}
    p = {"seller_name": "B", "items": [], "grand_total": 1.0}
    assert not Scorer().add(p, t)["whole_correct"]
    assert Scorer().add(p, t, ignore=["seller_name"])["whole_correct"]


def test_build_writes_only_done_and_clean(tmp_path):
    (tmp_path / "drafts").mkdir()
    ok = good_draft(tmp_path)
    open_ = good_draft(tmp_path, id="r002", done=False)
    bad = good_draft(tmp_path, id="r003")
    bad["target"]["seller_name"] = "Real Shop"
    for d in (ok, open_, bad):
        (tmp_path / "drafts" / f"{d['id']}.json").write_text(json.dumps(d))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/real_set.py"), "--root", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in (tmp_path / "labels.jsonl").read_text().splitlines()]
    assert [x["id"] for x in rows] == ["r001"] and rows[0]["ignore"] == ["buyer_name"]
    assert "1 drafts not done; 1 done but with errors" in r.stdout


def test_training_never_reads_real_data():
    for p in list((ROOT / "bahi").rglob("*.py")):
        if p.parts[-2] == "tools":
            continue
        assert "data/real" not in p.read_text(), p


@pytest.fixture
def client(tmp_path):
    return TestClient(R.create_app(tmp_path)), tmp_path


def test_api_requires_header_and_saves(client):
    c, out = client
    files = {"file": ("p.jpg", page(), "image/jpeg")}
    boxes = json.dumps([{"x": 10, "y": 30, "w": 300, "h": 30, "mode": "replace", "field": "seller_name",
                         "text": "Fake Traders"}])
    assert c.post("/api/save", files=files, data={"id": "r001", "boxes": boxes}).status_code == 403
    r = c.post("/api/save", files=files, data={"id": "r001", "boxes": boxes, "capture": "photo"}, headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["target"]["seller_name"] == "Fake Traders"
    assert sorted(p.name for p in out.iterdir()) == ["drafts", "r001.png", "redactions"]  # no original kept
    assert c.get("/api/info").json()["saved"] == ["r001"]


def test_api_preview_and_errors(client):
    c, _ = client
    files = {"file": ("p.jpg", page(), "image/jpeg")}
    r = c.post("/api/preview", files=files, data={"boxes": "[]"}, headers=H)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    r = c.post("/api/preview", files=files, data={"boxes": '[{"x":0,"y":0,"w":5,"h":5,"mode":"zap"}]'}, headers=H)
    assert r.status_code == 400
    r = c.post("/api/preview", files={"file": ("x.txt", b"hello", "text/plain")}, data={"boxes": "[]"}, headers=H)
    assert r.status_code == 400
    assert c.get("/api/fake", params={"field": "seller_gstin", "state": "29"}).json()["text"].startswith("29")
    assert c.get("/api/fake", params={"field": "seller_gstin"}).status_code == 400
    assert TestClient(R.create_app(), base_url="http://evil.example").get("/").status_code == 400
