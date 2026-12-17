import csv
import io
import json
import random
from dataclasses import dataclass
from datetime import date

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from bahi import gstin
from bahi.app import export
from bahi.app.engine import Engine, load_first_page
from bahi.app.server import create_app
from bahi.schema import PROMPT, canonical
from bahi.synth.content import make_invoice

H = {"X-Bahi": "1"}


@dataclass
class FakeEx:
    text: str


class FakeModel:
    """First call returns `first`; a re-ask returns the asked keys from `truth`."""

    def __init__(self, first, truth=None):
        self.first, self.truth, self.calls = first, truth or first, []

    def __call__(self, image, prompt, schema):
        self.calls.append(prompt)
        if prompt == PROMPT:
            return FakeEx(self.first if isinstance(self.first, str) else json.dumps(self.first))
        return FakeEx(json.dumps({k: self.truth[k] for k in schema["required"]}))


def invoice(seed=1, **over):
    inv = canonical(make_invoice(random.Random(seed)).gt)
    inv.update(over)
    return inv


def png_bytes(size=(320, 200)):
    buf = io.BytesIO()
    img = Image.new("RGB", size, "white")
    img.paste("black", (20, 20, size[0] // 2, size[1] // 2))  # not blank: blank pages are refused
    img.save(buf, format="PNG")
    return buf.getvalue()


def client_for(model, tmp_path):
    eng = Engine(model, root=tmp_path, today=lambda: date(2026, 12, 7))
    return TestClient(create_app(eng, "fake")), eng


def upload(c, name="bill.png", data=None, mime="image/png"):
    r = c.post("/api/docs", files=[("files", (name, data or png_bytes(), mime))], headers=H)
    assert r.status_code == 200
    return r.json()[0]


def test_upload_reads_and_checks_a_clean_invoice(tmp_path):
    inv = invoice()
    c, eng = client_for(FakeModel(inv), tmp_path)
    d = upload(c)
    eng.wait_idle()
    got = c.get(f"/api/docs/{d['id']}").json()
    assert got["status"] == "done" and got["pred"] == inv and got["flags"] == {} and got["reasked"] == []
    assert c.get(f"/api/docs/{d['id']}/image").headers["content-type"] == "image/png"


def test_bad_gstin_is_reasked_once_and_fixed(tmp_path):
    inv = invoice()
    g = inv["seller_gstin"]
    bad = dict(inv, seller_gstin=g[:2] + ("A" if g[2] != "A" else "B") + g[3:])
    model = FakeModel(bad, truth=inv)
    c, eng = client_for(model, tmp_path)
    d = upload(c)
    eng.wait_idle()
    got = c.get(f"/api/docs/{d['id']}").json()
    assert len(model.calls) == 2 and got["reasked"] == ["seller_gstin"] and got["reask_accepted"]
    assert got["pred"]["seller_gstin"] == g and got["flags"] == {}
    assert got["first_pred"]["seller_gstin"] == bad["seller_gstin"]  # the original reading is kept for transparency


def test_unparseable_answer_flags_whole_invoice(tmp_path):
    c, eng = client_for(FakeModel("I can't read this"), tmp_path)
    d = upload(c)
    eng.wait_idle()
    got = c.get(f"/api/docs/{d['id']}").json()
    assert got["status"] == "done" and got["pred"] is None and "*" in got["flags"]


def test_model_crash_marks_only_that_document_as_error(tmp_path):
    calls = {"n": 0}

    def flaky(image, prompt, schema):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return FakeEx(json.dumps(invoice()))

    c, eng = client_for(flaky, tmp_path)
    a, b = upload(c, "a.png"), upload(c, "b.png")
    eng.wait_idle()
    assert c.get(f"/api/docs/{a['id']}").json()["status"] == "error"
    assert c.get(f"/api/docs/{b['id']}").json()["status"] == "done"  # the queue kept going


def test_edit_is_rechecked_without_the_model_and_can_be_marked_reviewed(tmp_path):
    inv = invoice()
    model = FakeModel(inv)
    c, eng = client_for(model, tmp_path)
    d = upload(c)
    eng.wait_idle()
    n_calls = len(model.calls)
    broken = dict(inv, grand_total=inv["grand_total"] + 100)
    got = c.put(f"/api/docs/{d['id']}", json={"values": broken}, headers=H).json()
    assert got["edited"] and "grand_total" in got["flags"] and len(model.calls) == n_calls
    got = c.put(f"/api/docs/{d['id']}", json={"values": inv, "reviewed": True}, headers=H).json()
    assert got["flags"] == {} and got["reviewed"]


def test_pdf_first_page_is_read_and_multi_page_is_warned(tmp_path):
    buf = io.BytesIO()
    pages = [Image.new("RGB", (600, 800), "white"), Image.new("RGB", (600, 800), "gray")]
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
    img, n = load_first_page("bill.pdf", buf.getvalue())
    assert n == 2 and img.getpixel((10, 10)) == (255, 255, 255)
    c, eng = client_for(FakeModel(invoice()), tmp_path)
    d = upload(c, "bill.pdf", buf.getvalue(), "application/pdf")
    assert d["pages"] == 2 and "only page 1" in d["warnings"][0]


def test_phone_photo_rotation_is_applied():
    img = Image.new("RGB", (400, 300), "white")
    exif = img.getexif()
    exif[0x0112] = 6  # "rotate 90° clockwise to view"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    out, _ = load_first_page("photo.jpg", buf.getvalue())
    assert out.size == (300, 400)


@pytest.mark.parametrize("name,data,msg", [
    ("notes.txt", b"hello", "not an image or PDF"),
    ("IMG_0001.HEIC", b"\x00\x00", "HEIC"),
    ("broken.pdf", b"%PDF-1.4 garbage", "not a readable PDF"),
])
def test_unsupported_files_are_reported_not_crashed(tmp_path, name, data, msg):
    c, _ = client_for(FakeModel(invoice()), tmp_path)
    d = upload(c, name, data, "application/octet-stream")
    assert d["status"] == "error" and msg in d["error"]


def test_changes_need_app_header_and_local_host(tmp_path):
    c, _ = client_for(FakeModel(invoice()), tmp_path)
    r = c.post("/api/docs", files=[("files", ("a.png", png_bytes(), "image/png"))])
    assert r.status_code == 403  # a page on another site can't set X-Bahi without a pre-flight we never approve
    assert c.post("/api/clear").status_code == 403
    assert c.get("/api/docs", headers={"Host": "evil.example"}).status_code == 400  # DNS rebinding
    assert c.get("/api/docs").headers["cache-control"] == "no-store"


def test_clear_and_delete_remove_images_from_disk(tmp_path):
    c, eng = client_for(FakeModel(invoice()), tmp_path)
    a, b = upload(c), upload(c)
    eng.wait_idle()
    assert eng.image_path(a["id"]).exists()
    c.delete(f"/api/docs/{a['id']}", headers=H)
    assert not eng.image_path(a["id"]).exists() and len(c.get("/api/docs").json()) == 1
    c.post("/api/clear", headers=H)
    assert not eng.image_path(b["id"]).exists() and c.get("/api/docs").json() == []


# ---------- export ----------

def done_doc(inv, flags=None, reviewed=False):
    return {"status": "done", "pred": inv, "flags": flags or {}, "reviewed": reviewed, "filename": "x.jpg"}


def test_single_rate_invoice_uses_printed_taxes_and_portal_formats():
    inv = invoice(seller_gstin="27AAPFU0939F1ZV", place_of_supply="27", invoice_date="2025-04-03")
    inv["items"] = [dict(it, gst_rate=18.0) for it in inv["items"]]
    cols, rows = export.register_rows([done_doc(inv)], "purchase")
    assert len(rows) == 1
    r = dict(zip(cols, rows[0]))
    assert r["GSTIN of supplier"] == "27AAPFU0939F1ZV" and r["Invoice date"] == "03-04-2025"
    assert r["Place of supply"] == "27-Maharashtra" and r["Rate (%)"] == 18.0
    assert r["Central tax (₹)"] == round(inv["cgst"], 2) and r["Tax split"] == "as printed"
    assert r["Reviewed"] == "N" and r["Needs review"] == ""


def test_multi_rate_invoice_gets_one_row_per_rate_with_computed_split():
    inv = invoice(cgst=0.0, sgst=0.0, igst=999.0)
    inv["items"] = [dict(description="A", hsn="1006", qty=1, rate=1000, gst_rate=5.0, taxable_value=1000.0),
                    dict(description="B", hsn="8471", qty=1, rate=2000, gst_rate=18.0, taxable_value=2000.0),
                    dict(description="C", hsn="1006", qty=2, rate=500, gst_rate=5.0, taxable_value=1000.0)]
    cols, rows = export.register_rows([done_doc(inv)], "purchase")
    by_rate = {dict(zip(cols, r))["Rate (%)"]: dict(zip(cols, r)) for r in rows}
    assert set(by_rate) == {5.0, 18.0}
    assert by_rate[5.0]["Taxable value (₹)"] == 2000.0 and by_rate[5.0]["Integrated tax (₹)"] == 100.0
    assert by_rate[18.0]["Integrated tax (₹)"] == 360.0 and by_rate[18.0]["Tax split"] == "computed from rates"
    assert all(r["Invoice value (₹)"] == round(inv["grand_total"], 2) for r in by_rate.values())


def test_sales_layout_separates_b2b_and_b2c_and_uses_gstr1_dates():
    b2b = invoice(2, buyer_gstin=gstin.random_gstin(random.Random(5), "29"), invoice_date="2025-04-03")
    b2c = invoice(3, buyer_gstin=None)
    cols, rows = export.register_rows([done_doc(b2b), done_doc(b2c)], "sales")
    sections = [dict(zip(cols, r))["Section"] for r in rows]
    assert "B2B" in sections and "B2C" in sections
    r = dict(zip(cols, rows[0]))
    assert r["Invoice date"] == "03-Apr-2025" and r["Invoice Type"] == "Regular B2B"


def test_flags_and_unfinished_docs_in_export():
    inv = invoice()
    docs = [done_doc(inv, {"seller_gstin": ["Seller GSTIN check character should be X"]}),
            {"status": "reading", "pred": None, "flags": {}, "filename": "y.jpg"},
            {"status": "done", "pred": None, "flags": {"*": ["x"]}, "filename": "z.jpg"}]
    cols, rows = export.register_rows(docs)
    assert len(rows) >= 1 and all(dict(zip(cols, r))["Source file"] == "x.jpg" for r in rows)
    assert "seller_gstin" in dict(zip(cols, rows[0]))["Needs review"]


def test_csv_and_xlsx_downloads(tmp_path):
    inv = invoice()
    c, eng = client_for(FakeModel(inv), tmp_path)
    upload(c)
    eng.wait_idle()
    r = c.get("/api/export.csv?kind=purchase")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    assert r.content.startswith("﻿".encode())
    rows = list(csv.reader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert rows[0][0] == "GSTIN of supplier" and rows[1][0] == inv["seller_gstin"]

    from openpyxl import load_workbook
    r = c.get("/api/export.xlsx?kind=sales")
    wb = load_workbook(io.BytesIO(r.content))
    assert wb.sheetnames == ["GSTR-1 B2B", "B2C", "Line items", "About"]
    assert wb["Line items"].max_row == 1 + len(inv["items"])
    assert c.get("/api/export.pdf").status_code == 400


def test_computed_split_adds_up_to_printed_tax_to_the_paisa():
    items = [dict(description="A", hsn="1006", qty=1, rate=333.33, gst_rate=5.0, taxable_value=333.33),
             dict(description="B", hsn="8471", qty=1, rate=666.67, gst_rate=18.0, taxable_value=666.67),
             dict(description="C", hsn="3004", qty=1, rate=111.11, gst_rate=12.0, taxable_value=111.11)]
    exact = 333.33 * .05 + 666.67 * .18 + 111.11 * .12
    inv = invoice(items=items, cgst=round(exact / 2, 2), sgst=round(exact / 2, 2), igst=0.0)
    rows = export.rate_rows(inv)
    assert round(sum(r["cgst"] for r in rows), 2) == inv["cgst"]
    assert round(sum(r["sgst"] for r in rows), 2) == inv["sgst"]
    # 50 off the printed tax means the tax check failed: rows keep the computed values instead of absorbing ₹50
    far_off = export.rate_rows(dict(inv, cgst=inv["cgst"] + 50))
    assert abs(sum(r["cgst"] for r in far_off) - inv["cgst"]) < 0.05


def test_images_left_by_a_killed_session_are_deleted_on_start(tmp_path):
    stale = tmp_path / "session-20000101-000000"
    stale.mkdir()
    (stale / "abc.png").write_bytes(png_bytes())
    eng = Engine(FakeModel(invoice()), root=tmp_path)
    assert not stale.exists() and eng.dir.exists()


def test_stale_server_pidfile_never_signals_unrelated_processes(tmp_path):
    import os
    from bahi.app.server import stop_stale_server
    pf = tmp_path / "pid"
    pf.write_text(str(os.getpid()))  # this pytest process: not a llama-server, so it must survive
    stop_stale_server(pf)
    assert not pf.exists()
    pf.write_text("not a number")
    stop_stale_server(pf)
    assert not pf.exists()


def test_a_blank_page_is_refused_before_the_model_can_invent_an_invoice(tmp_path):
    model = FakeModel(invoice())
    c, eng = client_for(model, tmp_path)
    buf = io.BytesIO()
    Image.new("RGB", (800, 1000), "white").save(buf, format="PNG")
    d = upload(c, data=buf.getvalue())
    eng.wait_idle()
    assert d["status"] == "error" and "blank" in d["error"] and model.calls == []


def test_an_answer_cut_short_says_there_are_too_many_items(tmp_path):
    def cut_short(image, prompt, schema):
        ex = FakeEx('{"seller_name": "A", "items": [')
        ex.truncated = True
        return ex

    c, eng = client_for(cut_short, tmp_path)
    d = upload(c)
    eng.wait_idle()
    assert "more line items" in c.get(f"/api/docs/{d['id']}").json()["error"]


@pytest.mark.parametrize("bad", [{"items": ["x"]}, {"items": "x"}, {"seller_gstin": 27}, {"buyer_gstin": ["x"]},
                                 {"grand_total": {"a": 1}}])
def test_values_of_the_wrong_type_are_flagged_not_a_server_error(tmp_path, bad):
    c, eng = client_for(FakeModel(invoice()), tmp_path)
    d = upload(c)
    eng.wait_idle()
    r = c.put(f"/api/docs/{d['id']}", json={"values": invoice(**bad)}, headers=H)
    assert r.status_code == 200
    assert r.json()["flags"] or bad == {"buyer_gstin": ["x"]}
