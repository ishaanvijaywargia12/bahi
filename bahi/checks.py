"""Deterministic GST checks on an extracted invoice.

Each check returns CheckResult(name, ok, fields, message). `fields` names the JSON fields the
failure implicates, so the app can highlight them and the re-ask can target them.
Checks never modify values: they only report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from bahi import gstin
from bahi.schema import norm_date, norm_num, norm_state, norm_str

GST_START = date(2017, 7, 1)
# Rates in force at some point since GST began, including the 40% slab from September 2025.
GST_RATES = {0, 0.1, 0.25, 1, 1.5, 3, 5, 6, 7.5, 12, 18, 28, 40}
PLACEHOLDERS = {None, "NONE", "NULL", "N/A", "NA", "NIL", "-", "--", "?", "UNKNOWN"}
REGISTERED_COMPANY = re.compile(r"\b(PVT|PRIVATE|LTD|LIMITED|LLP)\b")
TOL = 1.0  # rupees; invoices round per line or per total, so allow ±₹1 on sums


@dataclass
class CheckResult:
    name: str
    ok: bool
    fields: list[str]
    message: str = ""


def _n(v: Any) -> float:
    x = norm_num(v)
    return 0.0 if x is None else x


def _missing(v: Any) -> bool:
    return norm_str(v) in PLACEHOLDERS


def check_required(inv: dict) -> list[CheckResult]:
    """Every tax invoice has a seller name and a number. No other check would notice if the model left them out."""
    return [CheckResult(k, not _missing(inv.get(k)), [k], f"{label} is missing" if _missing(inv.get(k)) else "")
            for k, label in (("seller_name", "Seller name"), ("invoice_number", "Invoice number"))]


def check_gstins(inv: dict) -> list[CheckResult]:
    out = []
    why = gstin.explain(inv.get("seller_gstin"))
    out.append(CheckResult("seller_gstin", why is None, ["seller_gstin"], f"Seller GSTIN {why}" if why else ""))
    if inv.get("buyer_gstin"):  # B2C invoices legitimately have no buyer GSTIN
        why = gstin.explain(inv.get("buyer_gstin"))
        out.append(CheckResult("buyer_gstin", why is None, ["buyer_gstin"], f"Buyer GSTIN {why}" if why else ""))
        # Seller and buyer are different registrations on a tax invoice. Found in M5: when re-asked for a seller GSTIN
        # that failed its checksum, the model once copied the buyer's (valid) GSTIN, which no other check catches.
        same = (inv.get("seller_gstin") or "").upper() == inv["buyer_gstin"].upper()
        out.append(CheckResult("gstins_distinct", not same, ["seller_gstin", "buyer_gstin"],
                               "Seller and buyer have the same GSTIN" if same else ""))
    elif REGISTERED_COMPANY.search(norm_str(inv.get("buyer_name")) or ""):
        # Without this, a buyer GSTIN the model missed turns a B2B invoice into a B2C one and nothing notices.
        out.append(CheckResult("buyer_gstin", False, ["buyer_gstin"], "The buyer is a company but no buyer GSTIN was read"))
    return out


def check_items(inv: dict) -> list[CheckResult]:
    out = []
    items = inv.get("items") or []
    # Asked to read an empty table, the model answers with one made-up row of zeros.
    if not any(_n(it.get("taxable_value")) for it in items):
        return [CheckResult("items_present", False, ["items"], "No line items found")]
    for i, it in enumerate(items):
        if _missing(it.get("description")):
            out.append(CheckResult(f"item_{i}_description", False, [f"items[{i}].description"],
                                   f"Item {i + 1}: description missing"))
        if norm_num(it.get("gst_rate")) not in GST_RATES:
            out.append(CheckResult(f"item_{i}_gst_rate", False, [f"items[{i}].gst_rate"],
                                   f"Item {i + 1}: {it.get('gst_rate')!r} is not a GST rate"))
        q, r, tv = norm_num(it.get("qty")), norm_num(it.get("rate")), norm_num(it.get("taxable_value"))
        if None in (q, r, tv):
            out.append(CheckResult(f"item_{i}_math", False, [f"items[{i}]"], f"Item {i + 1}: qty, rate or value missing"))
            continue
        # tolerance scales a little with size: rates are often printed rounded
        ok = abs(q * r - tv) <= max(TOL, 0.005 * abs(tv))
        out.append(CheckResult(f"item_{i}_math", ok, [f"items[{i}].qty", f"items[{i}].rate", f"items[{i}].taxable_value"],
                               "" if ok else f"Item {i + 1}: {q:g} × {r:.2f} = {q * r:.2f}, but value is {tv:.2f}"))
    s = sum(_n(it.get("taxable_value")) for it in items)
    tt = _n(inv.get("taxable_total"))
    ok = abs(s - tt) <= TOL
    out.append(CheckResult("items_sum", ok, ["taxable_total", "items"],
                           "" if ok else f"Line items add up to {s:.2f}, but taxable total is {tt:.2f}"))
    return out


def check_tax_regime(inv: dict) -> list[CheckResult]:
    """Intra-state supply -> CGST+SGST (equal), no IGST. Inter-state -> IGST only."""
    seller = (inv.get("seller_gstin") or "")[:2]
    pos = norm_state(inv.get("place_of_supply"))
    cgst, sgst, igst = _n(inv.get("cgst")), _n(inv.get("sgst")), _n(inv.get("igst"))
    out = []
    if pos not in gstin.STATES:
        out.append(CheckResult("place_of_supply", False, ["place_of_supply"], f"Unknown place of supply {pos!r}"))
        return out
    if seller not in gstin.STATES:
        return out  # already reported by the GSTIN check
    intra = seller == pos
    if intra:
        ok = igst == 0 and abs(cgst - sgst) <= 0.02
        msg = "" if ok else (f"Seller and place of supply are both {pos} (intra-state), so expected equal CGST and SGST "
                             f"and no IGST; got CGST {cgst:.2f}, SGST {sgst:.2f}, IGST {igst:.2f}")
    else:
        ok = cgst == 0 and sgst == 0
        msg = "" if ok else (f"Seller state {seller} differs from place of supply {pos} (inter-state), so expected IGST "
                             f"only; got CGST {cgst:.2f}, SGST {sgst:.2f}")
    out.append(CheckResult("tax_regime", ok, ["place_of_supply", "cgst", "sgst", "igst"], msg))
    return out


def check_tax_amount(inv: dict) -> list[CheckResult]:
    items = inv.get("items") or []
    if not items or any(norm_num(it.get("gst_rate")) is None for it in items):
        return []
    expected = sum(_n(it.get("taxable_value")) * _n(it.get("gst_rate")) / 100 for it in items)
    got = _n(inv.get("cgst")) + _n(inv.get("sgst")) + _n(inv.get("igst"))
    ok = abs(expected - got) <= max(TOL, 0.002 * expected)
    return [CheckResult("tax_amount", ok, ["cgst", "sgst", "igst", "items"],
                        "" if ok else f"Item rates imply tax of {expected:.2f}, but taxes add up to {got:.2f}")]


def check_totals(inv: dict) -> list[CheckResult]:
    parts = sum(_n(inv.get(k)) for k in ("taxable_total", "cgst", "sgst", "igst", "round_off"))
    gt = _n(inv.get("grand_total"))
    ro = _n(inv.get("round_off"))
    out = [CheckResult("grand_total", abs(parts - gt) <= 0.05,
                       ["grand_total", "taxable_total", "cgst", "sgst", "igst", "round_off"],
                       "" if abs(parts - gt) <= 0.05 else
                       f"Taxable + taxes + round-off = {parts:.2f}, but grand total is {gt:.2f}")]
    if gt <= 0:
        out.append(CheckResult("grand_total_positive", False, ["grand_total"], "Grand total is missing or zero"))
    if abs(ro) >= 1:
        out.append(CheckResult("round_off", False, ["round_off"], f"Round-off {ro:.2f} should be under ₹1"))
    return out


def check_date(inv: dict, today: date | None = None) -> list[CheckResult]:
    today = today or date.today()
    s = norm_date(inv.get("invoice_date"))
    try:
        d = date.fromisoformat(s) if s else None
    except ValueError:
        d = None
    if d is None:
        return [CheckResult("invoice_date", False, ["invoice_date"], f"Date {inv.get('invoice_date')!r} does not parse")]
    if d > today:
        return [CheckResult("invoice_date", False, ["invoice_date"], f"Date {d} is in the future")]
    if d < GST_START:
        return [CheckResult("invoice_date", False, ["invoice_date"], f"Date {d} is before GST began (2017-07-01)")]
    return [CheckResult("invoice_date", True, ["invoice_date"])]


def run_all(inv: dict, today: date | None = None) -> list[CheckResult]:
    return (check_required(inv) + check_gstins(inv) + check_items(inv) + check_tax_regime(inv) + check_tax_amount(inv)
            + check_totals(inv) + check_date(inv, today))


def failures(inv: dict, today: date | None = None) -> list[CheckResult]:
    return [c for c in run_all(inv, today) if not c.ok]
