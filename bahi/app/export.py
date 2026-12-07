"""Export reviewed invoices in the layouts the GST portal uses.

- `purchase` (default): bills you *received*, in the column layout of GSTR-2B's B2B table, so they can be matched against
  the portal's 2B statement before claiming input tax credit. This is what a shop photographing its supplier bills needs.
- `sales`: bills you *issued*, in the column layout of GSTR-1's B2B table. Invoices without a buyer GSTIN are B2C and
  don't belong in that table; they are marked `B2C` in the Section column (and get their own sheet in Excel).

Like the portal, there is one row per invoice per tax rate, and the invoice value repeats on each row. When an invoice
has a single rate, the taxes are the amounts printed on it. With several rates the invoice only prints total taxes, so
the per-rate split is computed (taxable × rate) and the row says so in "Tax split". Bahi's own columns at the end say
which fields still need review and whether a person marked the invoice checked.
"""

from __future__ import annotations

import csv
import io
from collections import OrderedDict
from datetime import date

from bahi.checks import TOL
from bahi.gstin import STATES
from bahi.schema import norm_date, norm_num, norm_state

PURCHASE_COLS = ["GSTIN of supplier", "Trade/Legal name", "Invoice number", "Invoice type", "Invoice date",
                 "Invoice value (₹)", "Place of supply", "Supply attract reverse charge", "Rate (%)",
                 "Taxable value (₹)", "Integrated tax (₹)", "Central tax (₹)", "State/UT tax (₹)", "Cess (₹)"]
SALES_COLS = ["Section", "GSTIN/UIN of Recipient", "Receiver Name", "Invoice Number", "Invoice date", "Invoice Value",
              "Place Of Supply", "Reverse Charge", "Applicable % of Tax Rate", "Invoice Type", "E-Commerce GSTIN",
              "Rate", "Taxable Value", "Cess Amount"]
BAHI_COLS = ["Tax split", "Needs review", "Reviewed", "Source file"]
ITEM_COLS = ["Invoice number", "Invoice date", "Seller GSTIN", "Description", "HSN/SAC", "Qty", "Rate (₹)",
             "GST rate (%)", "Taxable value (₹)", "Source file"]


def _num(v) -> float:
    x = norm_num(v)
    return 0.0 if x is None else round(x, 2)


def portal_date(v, style: str) -> str:
    """GSTR-2B shows dd-mm-yyyy; the GSTR-1 offline tool expects dd-mmm-yyyy. Unparseable dates are passed through."""
    iso = norm_date(v)
    try:
        d = date.fromisoformat(iso) if iso else None
    except ValueError:
        d = None
    if d is None:
        return "" if v is None else str(v)
    return d.strftime("%d-%m-%Y") if style == "2b" else d.strftime("%d-%b-%Y")


def place_of_supply(v) -> str:
    code = norm_state(v)
    return f"{code}-{STATES[code]}" if code in STATES else ("" if v is None else str(v))


def rate_rows(inv: dict) -> list[dict]:
    """One dict per GST rate: rate, taxable, igst, cgst, sgst, split ('as printed' | 'computed from rates')."""
    groups: OrderedDict[float, float] = OrderedDict()
    for it in inv.get("items") or []:
        r = _num(it.get("gst_rate"))
        groups[r] = groups.get(r, 0.0) + _num(it.get("taxable_value"))
    if not groups:
        groups[0.0] = _num(inv.get("taxable_total"))
    igst, cgst, sgst = _num(inv.get("igst")), _num(inv.get("cgst")), _num(inv.get("sgst"))
    if len(groups) == 1:
        (rate, taxable), = groups.items()
        return [{"rate": rate, "taxable": round(taxable, 2), "igst": igst, "cgst": cgst, "sgst": sgst,
                 "split": "as printed"}]
    inter = igst > 0 and cgst == 0 and sgst == 0
    out = []
    for rate, taxable in groups.items():
        tax = taxable * rate / 100
        out.append({"rate": rate, "taxable": round(taxable, 2),
                    "igst": round(tax, 2) if inter else 0.0,
                    "cgst": 0.0 if inter else round(tax / 2, 2), "sgst": 0.0 if inter else round(tax / 2, 2),
                    "split": "computed from rates"})
    # Rounding each rate separately can leave the rows a few paise off the printed totals. When the difference is
    # within the checks' ₹1 tolerance, put it on the largest row so the rows add up to exactly what is printed.
    # A bigger difference means the invoice failed the tax check and is flagged; then the computed values stay.
    biggest = max(out, key=lambda r: r["taxable"])
    for k, printed in (("igst", igst), ("cgst", cgst), ("sgst", sgst)):
        diff = round(printed - sum(r[k] for r in out), 2)
        if diff and abs(diff) <= TOL and biggest[k]:
            biggest[k] = round(biggest[k] + diff, 2)
    return out


def review_note(doc: dict) -> str:
    return "; ".join(f"{k}: {' / '.join(v)}" for k, v in (doc.get("flags") or {}).items())


def register_rows(docs: list[dict], kind: str = "purchase") -> tuple[list[str], list[list]]:
    cols = (PURCHASE_COLS if kind == "purchase" else SALES_COLS) + BAHI_COLS
    rows = []
    for doc in docs:
        inv = doc.get("pred")
        if doc.get("status") != "done" or not inv:
            continue
        extra = None
        for rr in rate_rows(inv):
            extra = [rr["split"], review_note(doc), "Y" if doc.get("reviewed") else "N", doc.get("filename", "")]
            if kind == "purchase":
                rows.append([inv.get("seller_gstin") or "", inv.get("seller_name") or "", inv.get("invoice_number") or "",
                             "Regular", portal_date(inv.get("invoice_date"), "2b"), _num(inv.get("grand_total")),
                             place_of_supply(inv.get("place_of_supply")), "N", rr["rate"], rr["taxable"],
                             rr["igst"], rr["cgst"], rr["sgst"], 0.0] + extra)
            else:
                b2b = bool(inv.get("buyer_gstin"))
                rows.append(["B2B" if b2b else "B2C", inv.get("buyer_gstin") or "", inv.get("buyer_name") or "",
                             inv.get("invoice_number") or "", portal_date(inv.get("invoice_date"), "gstr1"),
                             _num(inv.get("grand_total")), place_of_supply(inv.get("place_of_supply")), "N", "",
                             "Regular B2B" if b2b else "", "", rr["rate"], rr["taxable"], 0.0] + extra)
    return cols, rows


def item_rows(docs: list[dict]) -> list[list]:
    out = []
    for doc in docs:
        inv = doc.get("pred")
        if doc.get("status") != "done" or not inv:
            continue
        for it in inv.get("items") or []:
            out.append([inv.get("invoice_number") or "", portal_date(inv.get("invoice_date"), "2b"),
                        inv.get("seller_gstin") or "", it.get("description") or "", it.get("hsn") or "",
                        _num(it.get("qty")), _num(it.get("rate")), _num(it.get("gst_rate")),
                        _num(it.get("taxable_value")), doc.get("filename", "")])
    return out


def to_csv(docs: list[dict], kind: str = "purchase") -> bytes:
    cols, rows = register_rows(docs, kind)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    w.writerows(rows)
    return ("﻿" + buf.getvalue()).encode("utf-8")  # BOM so Excel opens ₹ and Indian names correctly


def to_xlsx(docs: list[dict], kind: str = "purchase") -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    bold, flag_fill = Font(bold=True), PatternFill("solid", fgColor="FDE2E1")
    money = "#,##0.00"

    def sheet(ws, cols, rows, money_cols=(), flag_col=None):
        ws.append(cols)
        for c in ws[1]:
            c.font, c.alignment = bold, Alignment(wrap_text=True, vertical="top")
        for r in rows:
            ws.append(r)
            if flag_col is not None and r[flag_col]:
                for c in ws[ws.max_row]:
                    c.fill = flag_fill
        for i, name in enumerate(cols, 1):
            ws.column_dimensions[get_column_letter(i)].width = min(45, max(12, len(name) + 2))
            if name in money_cols:
                for (c,) in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                    c.number_format = money
        ws.freeze_panes = "A2"

    cols, rows = register_rows(docs, kind)
    money_cols = {c for c in cols if "₹" in c or c in ("Invoice Value", "Taxable Value", "Cess Amount")}
    flag_col = cols.index("Needs review")
    ws = wb.active
    if kind == "purchase":
        ws.title = "Purchase register (2B)"
        sheet(ws, cols, rows, money_cols, flag_col)
    else:
        ws.title = "GSTR-1 B2B"
        sheet(ws, cols, [r for r in rows if r[0] == "B2B"], money_cols, flag_col)
        sheet(wb.create_sheet("B2C"), cols, [r for r in rows if r[0] == "B2C"], money_cols, flag_col)
    sheet(wb.create_sheet("Line items"), ITEM_COLS, item_rows(docs),
          {"Rate (₹)", "Taxable value (₹)"})
    notes = wb.create_sheet("About")
    for line in ["Made by Bahi, offline. Values were read from invoice images by a local model.",
                 "Rows shaded red have fields that failed a GST check or need confirming (see 'Needs review').",
                 "'Tax split: computed from rates' means the invoice printed only total tax, so it was split by rate.",
                 "Check flagged rows against the original before filing."]:
        notes.append([line])
    notes.column_dimensions["A"].width = 110
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
