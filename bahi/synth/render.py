"""Render an InvoiceContent to a clean page image with one of several layout templates.

Fonts: macOS system fonts, used locally to render training images (see DATA.md).
Every value printed comes from the ground truth, so the labels are exact by construction;
only the *presentation* (labels, date/number formats, layout) is randomised.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

from bahi.gstin import STATES
from bahi.synth.content import InvoiceContent, amount_in_words, inr

SYS = "/System/Library/Fonts/"
SUP = SYS + "Supplemental/"

# family -> (regular (path, index), bold (path, index))
FONTS: dict[str, tuple[tuple[str, int], tuple[str, int]]] = {
    "helvetica": ((SYS + "Helvetica.ttc", 0), (SYS + "Helvetica.ttc", 1)),
    "helveticaneue": ((SYS + "HelveticaNeue.ttc", 0), (SYS + "HelveticaNeue.ttc", 1)),
    "arial": ((SUP + "Arial.ttf", 0), (SUP + "Arial Bold.ttf", 0)),
    "verdana": ((SUP + "Verdana.ttf", 0), (SUP + "Verdana Bold.ttf", 0)),
    "tahoma": ((SUP + "Tahoma.ttf", 0), (SUP + "Tahoma Bold.ttf", 0)),
    "trebuchet": ((SUP + "Trebuchet MS.ttf", 0), (SUP + "Trebuchet MS Bold.ttf", 0)),
    "avenir": ((SYS + "Avenir Next.ttc", 7), (SYS + "Avenir Next.ttc", 0)),
    "gillsans": ((SUP + "GillSans.ttc", 0), (SUP + "GillSans.ttc", 1)),
    "kohinoor": ((SYS + "Kohinoor.ttc", 0), (SYS + "Kohinoor.ttc", 3)),
    "times": ((SUP + "Times New Roman.ttf", 0), (SUP + "Times New Roman Bold.ttf", 0)),
    "georgia": ((SUP + "Georgia.ttf", 0), (SUP + "Georgia Bold.ttf", 0)),
    "palatino": ((SYS + "Palatino.ttc", 0), (SYS + "Palatino.ttc", 2)),
    "couriernew": ((SUP + "Courier New.ttf", 0), (SUP + "Courier New Bold.ttf", 0)),
    "menlo": ((SYS + "Menlo.ttc", 0), (SYS + "Menlo.ttc", 1)),
    "courier": ((SYS + "Courier.ttc", 0), (SYS + "Courier.ttc", 1)),
    # handwriting-like
    "bradley": ((SUP + "Bradley Hand Bold.ttf", 0), (SUP + "Bradley Hand Bold.ttf", 0)),
    "noteworthy": ((SYS + "Noteworthy.ttc", 0), (SYS + "Noteworthy.ttc", 1)),
    "chalkboard": ((SUP + "Chalkboard.ttc", 0), (SUP + "Chalkboard.ttc", 1)),
    "markerfelt": ((SYS + "MarkerFelt.ttc", 0), (SYS + "MarkerFelt.ttc", 0)),
}
PRINT_FAMILIES = ["helvetica", "helveticaneue", "arial", "verdana", "tahoma", "trebuchet", "avenir",
                  "gillsans", "kohinoor", "times", "georgia", "palatino"]
MONO_FAMILIES = ["couriernew", "menlo", "courier"]
HAND_FAMILIES = ["bradley", "noteworthy", "chalkboard", "markerfelt"]
RUPEE_SAFE = {"kohinoor"}  # families verified to contain the ₹ glyph

TEMPLATES = ["classic", "modern", "thermal", "billto", "handwritten", "service"]
UNSEEN_TEMPLATE = "service"  # never used in training: measures layout generalisation


@lru_cache(maxsize=512)
def font(family: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path, idx = FONTS[family][1 if bold else 0]
    return ImageFont.truetype(path, size, index=idx)


# ---------------- presentation choices ----------------

@dataclass
class Style:
    family: str
    mono: str
    hand: str
    ink: tuple[int, int, int]
    accent: tuple[int, int, int]
    date_fmt: Callable[[date], str]
    money: Callable[[float], str]
    label: dict[str, str]
    pos_fmt: Callable[[str], str]
    show_hsn_label: str
    paper: tuple[int, int, int]


DATE_FORMATS: list[Callable[[date], str]] = [
    lambda d: d.strftime("%d/%m/%Y"),
    lambda d: d.strftime("%d-%m-%Y"),
    lambda d: d.strftime("%d.%m.%Y"),
    lambda d: d.strftime("%d/%m/%y"),
    lambda d: d.strftime("%d-%b-%Y"),
    lambda d: d.strftime("%d %B %Y"),
    lambda d: d.strftime("%b %d, %Y"),
    lambda d: d.strftime("%d-%b-%y"),
]

LABELS = {
    "title": ["TAX INVOICE", "Tax Invoice", "INVOICE", "GST INVOICE", "TAX INVOICE / BILL OF SUPPLY", "BILL"],
    "inv_no": ["Invoice No.", "Invoice No:", "Bill No.", "Inv. No.", "Invoice #", "Invoice Number"],
    "date": ["Date", "Invoice Date", "Dated", "Inv. Date", "Bill Date"],
    "gstin": ["GSTIN", "GSTIN/UIN", "GST No.", "GSTIN No.", "GST IN"],
    "pos": ["Place of Supply", "Place Of Supply", "POS", "State of Supply"],
    "buyer": ["Bill To", "Billed To", "Buyer", "Customer", "Details of Receiver (Billed to)", "M/s."],
    "desc": ["Description of Goods", "Description", "Particulars", "Item", "Product / Service"],
    "hsn": ["HSN/SAC", "HSN", "HSN Code", "HSN / SAC"],
    "qty": ["Qty", "Quantity", "QTY"],
    "rate": ["Rate", "Unit Price", "Rate (Rs.)", "Price"],
    "gst": ["GST %", "GST Rate", "Tax %", "GST"],
    "amount": ["Amount", "Taxable Value", "Taxable Amt", "Value"],
    "taxable": ["Taxable Value", "Sub Total", "Taxable Amount", "Total Taxable Value"],
    "total": ["Grand Total", "Total", "Invoice Total", "Net Amount", "Total Amount"],
    "round": ["Round Off", "Rounding", "Round off", "R/Off"],
}


def make_style(rng: random.Random, template: str) -> Style:
    family = rng.choice(PRINT_FAMILIES)
    rupee = "₹" if family in RUPEE_SAFE and rng.random() < 0.6 else rng.choice(["Rs.", "", "", "INR "])
    commas = rng.random() < 0.75

    def money(x: float, _r=rupee, _c=commas) -> str:
        s = inr(x) if _c else f"{x:.2f}"
        return f"{_r}{s}" if _r and _r != "" else s

    def pos_fmt(code: str) -> str:
        name = STATES[code]
        return rng.choice([f"{name} ({code})", f"{code}-{name}", f"{name}, Code: {code}", f"{code} - {name}",
                           f"{name}"])

    label = {k: rng.choice(v) for k, v in LABELS.items()}
    dark = rng.choice([(20, 20, 20), (0, 0, 0), (35, 35, 50), (40, 30, 30)])
    accent = rng.choice([(20, 60, 140), (150, 20, 30), (20, 110, 70), (90, 40, 120), (200, 90, 20), (40, 40, 40),
                         (0, 100, 140)])
    paper = rng.choice([(255, 255, 255)] * 4 + [(252, 250, 242), (255, 253, 235), (245, 248, 255)])
    if template == "handwritten":
        paper = rng.choice([(250, 238, 222), (255, 250, 230), (236, 244, 252), (248, 226, 226)])
    return Style(family=family, mono=rng.choice(MONO_FAMILIES), hand=rng.choice(HAND_FAMILIES), ink=dark,
                 accent=accent, date_fmt=rng.choice(DATE_FORMATS), money=money, label=label, pos_fmt=pos_fmt,
                 show_hsn_label=label["hsn"], paper=paper)


# ---------------- small drawing helpers ----------------

class Page:
    def __init__(self, w: int, h: int, style: Style):
        self.img = Image.new("RGB", (w, h), style.paper)
        self.d = ImageDraw.Draw(self.img)
        self.s = style
        self.w, self.h = w, h

    def text(self, xy, s, size=22, bold=False, fill=None, family=None, anchor="la"):
        f = font(family or self.s.family, size, bold)
        self.d.text(xy, s, font=f, fill=fill or self.s.ink, anchor=anchor)
        return f.getbbox(s, anchor=anchor)

    def width(self, s, size=22, bold=False, family=None) -> int:
        return int(font(family or self.s.family, size, bold).getlength(s))

    def line(self, xy, width=2, fill=None):
        self.d.line(xy, fill=fill or self.s.ink, width=width)

    def rect(self, box, outline=None, width=2, fill=None):
        self.d.rectangle(box, outline=outline if outline is not None else self.s.ink, width=width, fill=fill)

    def fit(self, s: str, max_w: int, size: int, bold=False, family=None) -> int:
        while size > 12 and self.width(s, size, bold, family) > max_w:
            size -= 1
        return size

    def crop(self, bottom: int, min_h: int = 0) -> Image.Image:
        return self.img.crop((0, 0, self.w, min(self.h, max(bottom, min_h))))


def logo(p: Page, x: int, y: int, size: int, name: str, rng: random.Random) -> None:
    initials = "".join(w[0] for w in name.split()[:2] if w[0].isalpha()).upper() or "S"
    kind = rng.choice(["circle", "square", "diamond", "none"])
    if kind == "none":
        return
    c = p.s.accent
    if kind == "circle":
        p.d.ellipse((x, y, x + size, y + size), fill=c)
    elif kind == "square":
        p.d.rounded_rectangle((x, y, x + size, y + size), radius=size // 6, fill=c)
    else:
        h = size // 2
        p.d.polygon([(x + h, y), (x + size, y + h), (x + h, y + size), (x, y + h)], fill=c)
    p.text((x + size // 2, y + size // 2), initials, size=int(size * 0.38), bold=True, fill=(255, 255, 255),
           anchor="mm")


def qty_str(q: float) -> str:
    return f"{q:g}"


def item_rows(content: InvoiceContent):
    for i, (it, ex) in enumerate(zip(content.gt["items"], content.extra["items"]), 1):
        yield i, it, ex


# ---------------- templates ----------------

def _meta_lines(c: InvoiceContent, s: Style, d: date) -> list[tuple[str, str]]:
    gt = c.gt
    return [(s.label["inv_no"], gt["invoice_number"]), (s.label["date"], s.date_fmt(d)),
            (s.label["pos"], s.pos_fmt(gt["place_of_supply"]))]


def _totals_lines(c: InvoiceContent, s: Style, rng: random.Random) -> list[tuple[str, str, bool]]:
    gt = c.gt
    out = [(s.label["taxable"], s.money(gt["taxable_total"]), False)]
    rates = sorted({it["gst_rate"] for it in gt["items"]})
    rate_txt = f" @{rates[0]:g}%" if len(rates) == 1 and rng.random() < 0.6 else ""
    if c.extra["inter_state"]:
        out.append((f"IGST{rate_txt}", s.money(gt["igst"]), False))
    else:
        half = f" @{rates[0] / 2:g}%" if rate_txt else ""
        out.append((f"CGST{half}", s.money(gt["cgst"]), False))
        out.append((f"SGST{half}" if rng.random() < 0.85 else f"UTGST{half}", s.money(gt["sgst"]), False))
        if rng.random() < 0.15:
            out.append(("IGST", s.money(0.0), False))
    if gt["round_off"] != 0 or rng.random() < 0.3:
        ro = gt["round_off"]
        out.append((s.label["round"], ("+" if ro > 0 else "") + f"{ro:.2f}", False))
    out.append((s.label["total"], s.money(gt["grand_total"]), True))
    return out


def render_classic(c: InvoiceContent, rng: random.Random, s: Style) -> Image.Image:
    W, H = 1240, 2400
    p = Page(W, H, s)
    gt, ex = c.gt, c.extra
    d = date.fromisoformat(gt["invoice_date"])
    m = rng.randint(50, 80)
    y = m
    p.text((W // 2, y), s.label["title"], size=34, bold=True, anchor="ma")
    if rng.random() < 0.5:
        p.text((W - m, y + 6), rng.choice(["Original for Recipient", "ORIGINAL", "Duplicate for Transporter"]),
               size=16, anchor="ra")
    y += 60
    p.rect((m, y, W - m, y + 210), width=2)
    mid = W // 2 + 40
    p.line((mid, y, mid, y + 210))
    lx = m + 14
    if rng.random() < 0.5:
        logo(p, lx, y + 14, 70, gt["seller_name"], rng)
        lx += 86
    sz = p.fit(gt["seller_name"], mid - lx - 10, 28, True)
    p.text((lx, y + 14), gt["seller_name"], size=sz, bold=True)
    yy = y + 54
    for ln in ex["seller_address"]:
        p.text((lx, yy), ln, size=19); yy += 26
    p.text((lx, yy), f"{s.label['gstin']}: {gt['seller_gstin']}", size=20, bold=rng.random() < 0.5); yy += 26
    if rng.random() < 0.6:
        p.text((lx, yy), f"Ph: {ex['seller_phone']}", size=18)
    yy = y + 16
    for k, v in _meta_lines(c, s, d):
        p.text((mid + 14, yy), f"{k}", size=20)
        p.text((mid + 230, yy), f": {v}", size=20, bold=k == s.label["inv_no"])
        yy += 34
    y += 210
    # buyer
    p.rect((m, y, W - m, y + 150), width=2)
    p.text((m + 14, y + 10), s.label["buyer"], size=18, bold=True)
    bn = gt["buyer_name"] or ""
    p.text((m + 14, y + 36), bn, size=24, bold=True)
    yy = y + 68
    if not ex["b2c"] or rng.random() < 0.5:
        p.text((m + 14, yy), ", ".join(ex["buyer_address"][:2]), size=18); yy += 26
    if gt["buyer_gstin"]:
        p.text((m + 14, yy), f"{s.label['gstin']}: {gt['buyer_gstin']}", size=20)
    y += 150
    # items table
    show_gst = rng.random() < 0.7
    cols = [("S.No", 70, "l"), (s.label["desc"], 0, "l"), (s.label["hsn"], 130, "c"), (s.label["qty"], 90, "r"),
            ("Unit", 80, "c"), (s.label["rate"], 140, "r")]
    if show_gst:
        cols.append((s.label["gst"], 90, "r"))
    cols.append((s.label["amount"], 170, "r"))
    fixed = sum(w for _, w, _ in cols)
    cols[1] = (cols[1][0], (W - 2 * m) - fixed, "l")
    xs = [m]
    for _, w, _ in cols:
        xs.append(xs[-1] + w)
    head_h = 44
    fill = s.accent if rng.random() < 0.4 else None
    p.rect((m, y, W - m, y + head_h), fill=fill, width=2)
    for (name, w, al), x in zip(cols, xs):
        size = p.fit(name, w - 10, 18, True)
        col = (255, 255, 255) if fill else s.ink
        tx = {"l": x + 6, "c": x + w // 2, "r": x + w - 6}[al]
        p.text((tx, y + 12), name, size=size, bold=True, fill=col, anchor={"l": "la", "c": "ma", "r": "ra"}[al])
    y += head_h
    row_h = 40
    top = y
    for i, it, e in item_rows(c):
        vals = [str(i), it["description"], it["hsn"], qty_str(it["qty"]), e["unit"], inr(it["rate"])]
        if show_gst:
            vals.append(f"{it['gst_rate']:g}%")
        vals.append(inr(it["taxable_value"]))
        for (name, w, al), x, v in zip(cols, xs, vals):
            size = p.fit(v, w - 10, 20)
            tx = {"l": x + 6, "c": x + w // 2, "r": x + w - 6}[al]
            p.text((tx, y + 10), v, size=size, anchor={"l": "la", "c": "ma", "r": "ra"}[al])
        y += row_h
    y += max(0, 6 - len(gt["items"])) * 20
    p.rect((m, top, W - m, y), width=2)
    for x in xs[1:-1]:
        p.line((x, top - head_h, x, y), width=1)
    # totals
    y += 10
    for k, v, bold in _totals_lines(c, s, rng):
        p.text((W - m - 260, y), k, size=22 if bold else 20, bold=bold, anchor="ra")
        p.text((W - m - 8, y), v, size=22 if bold else 20, bold=bold, anchor="ra")
        y += 34 if not bold else 40
    p.line((m, y, W - m, y), width=1)
    y += 12
    p.text((m + 8, y), "Amount in words: " + amount_in_words(gt["grand_total"]), size=18)
    y += 50
    if rng.random() < 0.6:
        p.text((m + 8, y), "Bank: " + rng.choice(["State Bank of India", "HDFC Bank", "Canara Bank", "ICICI Bank"])
               + f"  A/c No: {rng.randint(10**10, 10**12 - 1)}  IFSC: XXXX0{rng.randint(10000, 99999)}", size=17)
        y += 30
    p.text((m + 8, y), "Terms: Goods once sold will not be taken back. Subject to local jurisdiction.", size=16)
    p.text((W - m - 8, y + 30), f"For {gt['seller_name']}", size=19, bold=True, anchor="ra")
    p.text((W - m - 8, y + 110), "Authorised Signatory", size=17, anchor="ra")
    return p.crop(y + 150, 1754)


def render_modern(c: InvoiceContent, rng: random.Random, s: Style) -> Image.Image:
    W, H = 1240, 2400
    p = Page(W, H, s)
    gt, ex = c.gt, c.extra
    d = date.fromisoformat(gt["invoice_date"])
    band = rng.randint(170, 220)
    p.d.rectangle((0, 0, W, band), fill=s.accent)
    logo_s = 90
    m = 60
    p.d.ellipse((m, 40, m + logo_s, 40 + logo_s), fill=(255, 255, 255))
    initials = "".join(w[0] for w in gt["seller_name"].split()[:2]).upper()
    p.text((m + logo_s // 2, 40 + logo_s // 2), initials, size=34, bold=True, fill=s.accent, anchor="mm")
    title = s.label["title"].upper()
    tsz = p.fit(title, 380, 40, True)
    name_w = W - 2 * m - logo_s - 24 - p.width(title, tsz, True) - 30
    sz = p.fit(gt["seller_name"], name_w, 34, True)
    p.text((m + logo_s + 24, 44), gt["seller_name"], size=sz, bold=True, fill=(255, 255, 255))
    p.text((m + logo_s + 24, 96), ", ".join(ex["seller_address"][:2]), size=18, fill=(235, 235, 235))
    p.text((m + logo_s + 24, 124), f"{s.label['gstin']} {gt['seller_gstin']}", size=19, fill=(255, 255, 255))
    p.text((W - m, 50), title, size=tsz, bold=True, fill=(255, 255, 255), anchor="ra")
    y = band + 40
    # left: buyer, right: meta
    p.text((m, y), s.label["buyer"].upper(), size=17, bold=True, fill=s.accent)
    p.text((m, y + 28), gt["buyer_name"] or "Walk-in Customer", size=24, bold=True)
    yy = y + 62
    for ln in ex["buyer_address"]:
        p.text((m, yy), ln, size=18); yy += 25
    if gt["buyer_gstin"]:
        p.text((m, yy), f"{s.label['gstin']}: {gt['buyer_gstin']}", size=19); yy += 25
    my = y
    for k, v in _meta_lines(c, s, d):
        p.text((W - m - 330, my), k.rstrip(":").upper(), size=16, bold=True, fill=s.accent)
        p.text((W - m, my), v, size=20, anchor="ra")
        my += 36
    y = max(yy, my) + 40
    cols = [(s.label["desc"], 0, "l"), (s.label["hsn"], 140, "l"), (s.label["qty"], 100, "r"),
            (s.label["rate"], 160, "r"), (s.label["gst"], 100, "r"), (s.label["amount"], 180, "r")]
    fixed = sum(w for _, w, _ in cols)
    cols[0] = (cols[0][0], W - 2 * m - fixed, "l")
    xs = [m]
    for _, w, _ in cols:
        xs.append(xs[-1] + w)
    p.line((m, y, W - m, y), width=3, fill=s.accent)
    for (name, w, al), x in zip(cols, xs):
        tx = x + (w - 6 if al == "r" else 6)
        p.text((tx, y + 12), name.upper(), size=p.fit(name.upper(), w - 8, 16, True), bold=True,
               anchor="ra" if al == "r" else "la", fill=s.accent)
    y += 48
    zebra = tuple(max(0, v - 12) for v in s.paper)
    for i, it, e in item_rows(c):
        if i % 2 == 0:
            p.d.rectangle((m, y - 4, W - m, y + 38), fill=zebra)
        vals = [it["description"], it["hsn"], f"{qty_str(it['qty'])} {e['unit'].lower()}", inr(it["rate"]),
                f"{it['gst_rate']:g}%", inr(it["taxable_value"])]
        for (name, w, al), x, v in zip(cols, xs, vals):
            tx = x + (w - 6 if al == "r" else 6)
            p.text((tx, y + 6), v, size=p.fit(v, w - 8, 20), anchor="ra" if al == "r" else "la")
        y += 42
    p.line((m, y + 4, W - m, y + 4), width=1)
    y += 24
    for k, v, bold in _totals_lines(c, s, rng):
        if bold:
            p.d.rectangle((W - m - 470, y - 6, W - m, y + 42), fill=s.accent)
            p.text((W - m - 455, y + 4), k.upper(), size=22, bold=True, fill=(255, 255, 255))
            p.text((W - m - 12, y + 4), v, size=24, bold=True, fill=(255, 255, 255), anchor="ra")
            y += 56
        else:
            p.text((W - m - 455, y), k, size=20)
            p.text((W - m - 12, y), v, size=20, anchor="ra")
            y += 34
    y += 10
    p.text((m, y), amount_in_words(gt["grand_total"]), size=18, family=s.family)
    y += 60
    p.text((m, y), rng.choice(["Thank you for your business!", "Payment due within 15 days.",
                               "E. & O.E."]), size=18, fill=s.accent)
    return p.crop(y + 80, 1754)


def render_thermal(c: InvoiceContent, rng: random.Random, s: Style) -> Image.Image:
    W, H = 576, 3200
    p = Page(W, H, s)
    p.img.paste((255, 255, 255), (0, 0, W, H))
    fam = s.mono
    gt, ex = c.gt, c.extra
    d = date.fromisoformat(gt["invoice_date"])
    fs = 20
    cpl = 40  # characters per line on an 80 mm printer
    y = 30

    def center(t, bold=False, size=fs):
        nonlocal y
        p.text((W // 2, y), t, size=p.fit(t, W - 20, size, bold, fam), bold=bold, family=fam, anchor="ma")
        y += int(size * 1.35)

    def lr(left, right, bold=False):
        nonlocal y
        lw = p.width(left + "  ", fs, bold, fam)
        p.text((14, y), left, size=fs, bold=bold, family=fam)
        p.text((W - 14, y), right, size=p.fit(right, W - 28 - lw, fs, bold, fam), bold=bold, family=fam,
               anchor="ra")
        y += int(fs * 1.35)

    def dash():
        nonlocal y
        p.text((W // 2, y), "-" * cpl, size=fs, family=fam, anchor="ma")
        y += int(fs * 1.2)

    center(gt["seller_name"].upper(), bold=True, size=24)
    for ln in ex["seller_address"][:2]:
        center(ln)
    center(f"GSTIN: {gt['seller_gstin']}")
    center(s.label["title"].upper(), bold=True)
    dash()
    lr(f"{s.label['inv_no']}", gt["invoice_number"])
    lr("Date:", s.date_fmt(d) + (f" {rng.randint(9, 21):02d}:{rng.randint(0, 59):02d}" if rng.random() < .5 else ""))
    if gt["buyer_name"]:
        lr("Customer:", gt["buyer_name"])
    if gt["buyer_gstin"]:
        lr("Cust GSTIN:", gt["buyer_gstin"])
    # place of supply printed only if inter-state or randomly (else implied = seller state)
    if ex["inter_state"] or rng.random() < 0.6:
        lr("POS:", s.pos_fmt(gt["place_of_supply"]))
    dash()
    lr("Item", "Amount", bold=True)
    dash()
    for i, it, e in item_rows(c):
        p.text((14, y), it["description"], size=p.fit(it["description"], W - 28, fs, family=fam), family=fam)
        y += int(fs * 1.3)
        lr(f"  {qty_str(it['qty'])} x {inr(it['rate'])}  HSN:{it['hsn']} {it['gst_rate']:g}%",
           inr(it["taxable_value"]))
    dash()
    for k, v, bold in _totals_lines(c, s, rng):
        lr(k, v.replace("₹", ""), bold=bold)
    dash()
    center(rng.choice(["THANK YOU! VISIT AGAIN", "Thank you for shopping", "** No Exchange Without Bill **"]))
    return p.crop(y + 40)


def render_billto(c: InvoiceContent, rng: random.Random, s: Style) -> Image.Image:
    W, H = 1240, 2400
    p = Page(W, H, s)
    gt, ex = c.gt, c.extra
    d = date.fromisoformat(gt["invoice_date"])
    m = 64
    y = 56
    if rng.random() < 0.7:
        logo(p, W // 2 - 45, y, 90, gt["seller_name"], rng)
        y += 104
    p.text((W // 2, y), gt["seller_name"], size=p.fit(gt["seller_name"], W - 2 * m, 36, True), bold=True,
           anchor="ma")
    y += 50
    p.text((W // 2, y), " | ".join(ex["seller_address"]), size=18, anchor="ma"); y += 28
    p.text((W // 2, y), f"{s.label['gstin']}: {gt['seller_gstin']}   Mob: {ex['seller_phone']}", size=18,
           anchor="ma"); y += 40
    p.d.rectangle((m, y, W - m, y + 46), fill=s.accent)
    p.text((W // 2, y + 10), s.label["title"].upper(), size=24, bold=True, fill=(255, 255, 255), anchor="ma")
    y += 60
    # meta row
    metas = _meta_lines(c, s, d)
    seg = (W - 2 * m) // 3
    for i, (k, v) in enumerate(metas):
        p.text((m + i * seg + 8, y), k, size=16, bold=True)
        p.text((m + i * seg + 8, y + 24), v, size=p.fit(v, seg - 16, 20), bold=False)
    y += 70
    # two boxes
    bw = (W - 2 * m - 20) // 2
    for j, title in enumerate([s.label["buyer"], "Shipped To"]):
        x0 = m + j * (bw + 20)
        p.rect((x0, y, x0 + bw, y + 170), width=2, outline=s.accent)
        p.text((x0 + 12, y + 10), title, size=17, bold=True, fill=s.accent)
        p.text((x0 + 12, y + 38), gt["buyer_name"] or "Cash Sale", size=p.fit(gt["buyer_name"] or "Cash Sale",
                                                                               bw - 24, 22, True), bold=True)
        yy = y + 70
        for ln in ex["buyer_address"][:2]:
            p.text((x0 + 12, yy), ln, size=17); yy += 24
        if gt["buyer_gstin"]:
            p.text((x0 + 12, yy), f"GSTIN: {gt['buyer_gstin']}", size=18)
    y += 190
    cols = [("#", 50, "l"), (s.label["desc"], 0, "l"), (s.label["hsn"], 120, "c"), (s.label["qty"], 90, "r"),
            (s.label["rate"], 140, "r"), (s.label["gst"], 80, "r"), (s.label["amount"], 170, "r")]
    order = list(range(len(cols)))
    if rng.random() < 0.4:  # some layouts put HSN after the amount columns
        order = [0, 1, 3, 4, 2, 5, 6]
    cols = [cols[i] for i in order]
    fixed = sum(w for _, w, _ in cols)
    cols = [(n, w if w else W - 2 * m - fixed, a) for n, w, a in cols]
    xs = [m]
    for _, w, _ in cols:
        xs.append(xs[-1] + w)
    p.rect((m, y, W - m, y + 40), width=2)
    for (name, w, al), x in zip(cols, xs):
        tx = {"l": x + 6, "c": x + w // 2, "r": x + w - 6}[al]
        p.text((tx, y + 10), name, size=p.fit(name, w - 8, 17, True), bold=True,
               anchor={"l": "la", "c": "ma", "r": "ra"}[al])
    y += 40
    top = y
    for i, it, e in item_rows(c):
        raw = [str(i), it["description"], it["hsn"], qty_str(it["qty"]), inr(it["rate"]), f"{it['gst_rate']:g}",
               inr(it["taxable_value"])]
        vals = [raw[k] for k in order]
        for (name, w, al), x, v in zip(cols, xs, vals):
            tx = {"l": x + 6, "c": x + w // 2, "r": x + w - 6}[al]
            p.text((tx, y + 9), v, size=p.fit(v, w - 8, 19), anchor={"l": "la", "c": "ma", "r": "ra"}[al])
        y += 38
        p.line((m, y, W - m, y), width=1, fill=(170, 170, 170))
    p.rect((m, top - 40, W - m, y), width=2)
    y += 16
    # HSN-wise tax summary (common on Indian invoices) then totals
    if rng.random() < 0.5:
        p.text((m, y), "Tax Summary", size=18, bold=True); y += 28
        by_rate: dict[float, float] = {}
        for it in gt["items"]:
            by_rate[it["gst_rate"]] = by_rate.get(it["gst_rate"], 0) + it["taxable_value"]
        for r, tv in sorted(by_rate.items()):
            tax = tv * r / 100
            txt = (f"GST {r:g}%:  Taxable {inr(tv)}  " +
                   (f"IGST {inr(tax)}" if ex["inter_state"] else f"CGST {inr(tax / 2)}  SGST {inr(tax / 2)}"))
            p.text((m, y), txt, size=17); y += 26
        y += 10
    for k, v, bold in _totals_lines(c, s, rng):
        p.text((W - m - 250, y), k + ":", size=21 if bold else 19, bold=bold, anchor="ra")
        p.text((W - m - 6, y), v, size=21 if bold else 19, bold=bold, anchor="ra")
        y += 32
    y += 10
    p.text((m, y), amount_in_words(gt["grand_total"]), size=17, bold=True)
    y += 70
    p.text((m, y), "Receiver's Signature", size=17)
    p.text((W - m, y), f"for {gt['seller_name']}", size=17, bold=True, anchor="ra")
    return p.crop(y + 60, 1754)


def render_handwritten(c: InvoiceContent, rng: random.Random, s: Style) -> Image.Image:
    """A pre-printed bill book page filled in by hand (very common with small shops)."""
    W, H = 1240, 1754
    p = Page(W, H, s)
    gt, ex = c.gt, c.extra
    d = date.fromisoformat(gt["invoice_date"])
    printed = s.accent  # bill books are usually printed in one colour
    ink = rng.choice([(20, 40, 150), (15, 15, 60), (30, 30, 30)])
    hand = s.hand
    m = 60

    def write(xy, t, size=28, anchor="la"):
        x, y0 = xy
        jitter = rng.randint(-3, 3)
        p.text((x + rng.randint(-4, 4), y0 + jitter), t, size=size + rng.randint(-2, 2), fill=ink, family=hand,
               anchor=anchor)

    y = 40
    p.text((W // 2, y), s.label["title"].upper(), size=22, bold=True, fill=printed, anchor="ma"); y += 36
    p.text((W // 2, y), gt["seller_name"].upper(), size=p.fit(gt["seller_name"].upper(), W - 2 * m, 44, True,
                                                               "times"),
           bold=True, fill=printed, family="times", anchor="ma"); y += 60
    p.text((W // 2, y), ", ".join(ex["seller_address"]), size=18, fill=printed, anchor="ma"); y += 30
    p.text((W // 2, y), f"GSTIN : {gt['seller_gstin']}", size=21, bold=True, fill=printed, anchor="ma"); y += 44
    p.line((m, y, W - m, y), width=3, fill=printed); y += 20
    p.text((m, y), "No.", size=22, fill=printed)
    write((m + 60, y - 6), gt["invoice_number"])
    p.text((W - m - 330, y), "Date", size=22, fill=printed)
    write((W - m - 260, y - 6), s.date_fmt(d))
    y += 56
    p.text((m, y), "M/s.", size=22, fill=printed)
    p.line((m + 60, y + 30, W - m, y + 30), width=1, fill=printed)
    write((m + 80, y - 8), gt["buyer_name"] or "Cash")
    y += 52
    p.text((m, y), "GSTIN", size=20, fill=printed)
    p.line((m + 80, y + 28, m + 560, y + 28), width=1, fill=printed)
    if gt["buyer_gstin"]:
        write((m + 100, y - 8), gt["buyer_gstin"], size=27)
    p.text((m + 600, y), "Place of Supply", size=20, fill=printed)
    p.line((m + 760, y + 28, W - m, y + 28), width=1, fill=printed)
    write((m + 780, y - 8), s.pos_fmt(gt["place_of_supply"]), size=26)
    y += 60
    cols = [("Sl.", 60), ("Particulars", 0), ("HSN", 130), ("Qty", 90), ("Rate", 140), ("GST%", 80),
            ("Amount", 180)]
    fixed = sum(w for _, w in cols)
    cols = [(n, w if w else W - 2 * m - fixed) for n, w in cols]
    xs = [m]
    for _, w in cols:
        xs.append(xs[-1] + w)
    table_top = y
    p.rect((m, y, W - m, y + 44), width=2, outline=printed)
    for (name, w), x in zip(cols, xs):
        p.text((x + w // 2, y + 11), name, size=19, bold=True, fill=printed, anchor="ma")
    y += 44
    rows = max(10, len(gt["items"]) + 2)
    row_h = 52
    for r in range(rows):
        p.line((m, y + (r + 1) * row_h, W - m, y + (r + 1) * row_h), width=1, fill=printed)
    for i, it, e in item_rows(c):
        vals = [str(i), it["description"], it["hsn"], qty_str(it["qty"]), f"{it['rate']:.2f}",
                f"{it['gst_rate']:g}", f"{it['taxable_value']:.2f}"]
        for k, ((name, w), x, v) in enumerate(zip(cols, xs, vals)):
            size = min(28, p.fit(v, w - 10, 28, family=hand))
            if k in (0, 1):
                write((x + 8, y + (i - 1) * row_h + 8), v, size=size)
            else:
                write((x + w - 8, y + (i - 1) * row_h + 8), v, size=size, anchor="ra")
    y += rows * row_h
    p.rect((m, table_top, W - m, y), width=2, outline=printed)
    for x in xs[1:-1]:
        p.line((x, table_top, x, y), width=1, fill=printed)
    y += 12
    tl = _totals_lines(c, s, rng)
    for k, v, bold in tl:
        p.text((W - m - 330, y + 4), k, size=20, bold=bold, fill=printed)
        write((W - m - 8, y - 4), v.replace("₹", "").replace("Rs.", "").replace("INR ", ""), anchor="ra")
        y += 46
    p.text((m, y), "Rupees in words:", size=18, fill=printed)
    words = amount_in_words(gt["grand_total"]).replace("Rupees ", "")
    write((m + 190, y - 8), words[:60], size=24)
    y += 70
    p.text((W - m, y + 40), f"For {gt['seller_name']}", size=19, bold=True, fill=printed, anchor="ra")
    return p.img


def render_service(c: InvoiceContent, rng: random.Random, s: Style) -> Image.Image:
    """Held-out layout: letter-style service invoice, seller block right-aligned, meta as a key/value list."""
    W, H = 1240, 2400
    p = Page(W, H, s)
    gt, ex = c.gt, c.extra
    d = date.fromisoformat(gt["invoice_date"])
    m = 90
    y = 70
    p.text((m, y), s.label["title"], size=46, bold=False, fill=s.accent)
    p.text((W - m, y), gt["seller_name"], size=p.fit(gt["seller_name"], 560, 26, True), bold=True, anchor="ra")
    yy = y + 38
    for ln in ex["seller_address"] + [f"GSTIN {gt['seller_gstin']}", ex["seller_phone"]]:
        p.text((W - m, yy), ln, size=18, anchor="ra"); yy += 25
    y = yy + 30
    p.text((m, y), "Invoice to", size=18, fill=s.accent); y += 28
    p.text((m, y), gt["buyer_name"] or "-", size=24, bold=True); y += 34
    for ln in ex["buyer_address"]:
        p.text((m, y), ln, size=18); y += 25
    if gt["buyer_gstin"]:
        p.text((m, y), f"GSTIN {gt['buyer_gstin']}", size=18); y += 25
    y += 20
    for k, v in _meta_lines(c, s, d):
        p.text((m, y), k.rstrip(":"), size=19, fill=(110, 110, 110))
        p.text((m + 260, y), v, size=19); y += 30
    y += 30
    cols = [(s.label["desc"], 0), ("SAC/HSN", 140), (s.label["qty"], 100), (s.label["rate"], 160), ("GST", 90),
            (s.label["amount"], 180)]
    fixed = sum(w for _, w in cols)
    cols = [(n, w if w else W - 2 * m - fixed) for n, w in cols]
    xs = [m]
    for _, w in cols:
        xs.append(xs[-1] + w)
    for (n, w), x in zip(cols, xs):
        p.text((x + (w - 4 if x != m else 0), y), n, size=18, bold=True, anchor="ra" if x != m else "la")
    y += 32
    p.line((m, y, W - m, y), width=1); y += 12
    for i, it, e in item_rows(c):
        vals = [it["description"], it["hsn"], qty_str(it["qty"]), inr(it["rate"]), f"{it['gst_rate']:g}%",
                inr(it["taxable_value"])]
        for (n, w), x, v in zip(cols, xs, vals):
            p.text((x + (w - 4 if x != m else 0), y), v, size=p.fit(v, w - 8, 20),
                   anchor="ra" if x != m else "la")
        y += 36
    p.line((m, y, W - m, y), width=1); y += 18
    for k, v, bold in _totals_lines(c, s, rng):
        p.text((W - m - 300, y), k, size=20, bold=bold)
        p.text((W - m - 4, y), v, size=20, bold=bold, anchor="ra"); y += 32
    y += 40
    p.text((m, y), amount_in_words(gt["grand_total"]), size=17, fill=(90, 90, 90))
    return p.crop(y + 90, 1754)


RENDERERS = {
    "classic": render_classic, "modern": render_modern, "thermal": render_thermal, "billto": render_billto,
    "handwritten": render_handwritten, "service": render_service,
}


def render(content: InvoiceContent, template: str, rng: random.Random) -> Image.Image:
    style = make_style(rng, template)
    return RENDERERS[template](content, rng, style)
