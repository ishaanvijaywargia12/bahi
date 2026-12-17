"""The extraction target: one JSON object per invoice.

Kept deliberately flat and small. Every field the model emits is one the GSTR-1 style export
or a deterministic check needs. Key order is fixed so training targets are consistent.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any

HEADER_FIELDS = [
    "seller_name",
    "seller_gstin",
    "buyer_name",
    "buyer_gstin",       # null for B2C (unregistered buyer)
    "invoice_number",
    "invoice_date",      # YYYY-MM-DD
    "place_of_supply",   # 2-digit GST state code, e.g. "29"
]
ITEM_FIELDS = ["description", "hsn", "qty", "rate", "gst_rate", "taxable_value"]
TOTAL_FIELDS = ["taxable_total", "cgst", "sgst", "igst", "round_off", "grand_total"]

STRING_FIELDS = {"seller_name", "seller_gstin", "buyer_name", "buyer_gstin", "invoice_number",
                 "invoice_date", "place_of_supply", "description", "hsn"}
MONEY_FIELDS = {"rate", "taxable_value", "taxable_total", "cgst", "sgst", "igst", "round_off", "grand_total"}

PROMPT = (
    "Extract this Indian GST invoice as JSON with exactly these keys:\n"
    '{"seller_name": str, "seller_gstin": str, "buyer_name": str|null, "buyer_gstin": str|null, '
    '"invoice_number": str, "invoice_date": "YYYY-MM-DD", "place_of_supply": "2-digit GST state code", '
    '"items": [{"description": str, "hsn": str, "qty": number, "rate": number, "gst_rate": number, '
    '"taxable_value": number}], '
    '"taxable_total": number, "cgst": number, "sgst": number, "igst": number, "round_off": number, '
    '"grand_total": number}\n'
    "Use 0 for taxes that are not charged and null for fields that are not on the invoice. "
    "Output only the JSON."
)


def canonical(inv: dict[str, Any]) -> dict[str, Any]:
    """Return the invoice with keys in the fixed order: unknown keys dropped, and values of the wrong type made safe
    for the checks (a number where text belongs becomes text; a list or object where a value belongs becomes null)."""
    items = inv.get("items")
    out = {k: _scalar(k, inv.get(k)) for k in HEADER_FIELDS}
    out["items"] = [{k: _scalar(k, it.get(k)) for k in ITEM_FIELDS}
                    for it in (items if isinstance(items, list) else []) if isinstance(it, dict)]
    out.update({k: _scalar(k, inv.get(k)) for k in TOTAL_FIELDS})
    return out


def _scalar(key: str, v: Any) -> Any:
    if isinstance(v, (dict, list, bool)):
        return None
    return str(v) if key in STRING_FIELDS and isinstance(v, (int, float)) else v


def to_target(inv: dict[str, Any]) -> str:
    """The exact string the model is trained to produce (compact JSON, fixed key order)."""
    return json.dumps(canonical(inv), ensure_ascii=False, separators=(",", ":"))


# ---------- parsing model output ----------

def extract_json(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of a model response (tolerates ```json fences and chatter)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


# ---------- normalisation (used by both evaluation and the app) ----------

def norm_str(v: Any) -> str | None:
    if v is None:
        return None
    s = re.sub(r"\s+", " ", str(v)).strip().upper()
    return s or None


def norm_code(v: Any) -> str | None:
    """GSTIN / HSN / invoice number: case- and whitespace-insensitive."""
    s = norm_str(v)
    return re.sub(r"\s", "", s) if s else None


def norm_num(v: Any) -> float | None:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    s = re.sub(r"[^0-9.\-]", "", str(v).replace(",", ""))
    try:
        return round(float(s), 2)
    except ValueError:
        return None


_DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
                 "%d-%b-%Y", "%d %b %Y", "%d %B %Y", "%d-%b-%y", "%b %d, %Y", "%d/%b/%Y"]


def norm_date(v: Any) -> str | None:
    """Return ISO YYYY-MM-DD if the value parses as a date, else the cleaned string."""
    if v is None:
        return None
    if isinstance(v, (date, datetime)):
        return v.strftime("%Y-%m-%d")
    s = str(v).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return s or None


def norm_state(v: Any) -> str | None:
    """Place of supply -> 2-digit code. Accepts '29', '29-Karnataka', 'Karnataka (29)', 'Karnataka'."""
    from bahi.gstin import STATES

    if v is None:
        return None
    s = str(v).strip()
    m = re.search(r"\b(\d{1,2})\b", s)
    if m:
        return m.group(1).zfill(2)
    low = s.lower()
    for code, name in STATES.items():
        if name.lower() == low:
            return code
    return s.upper() or None
