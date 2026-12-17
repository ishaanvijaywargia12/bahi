"""Check → one constrained re-ask → flag.

1. Run the deterministic GST checks (bahi/checks.py) on the model's first answer.
2. If any fail, ask the model **once** more about just the implicated fields. The re-ask shows its previous answer and
   the failed rules in plain words, and (on llama.cpp) forces the answer's shape with a JSON schema: exactly those keys,
   GSTINs in the 15-character pattern, the state code as 2 digits, the date as YYYY-MM-DD.
3. Keep the re-asked values only if fewer checks fail with them. Otherwise keep the first answer.
4. Whatever still fails is **flagged** for the user, field by field, with the reason. Nothing is ever silently "fixed":
   every value in the output is one the model read from the image.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from PIL import Image

from bahi import checks
from bahi.schema import HEADER_FIELDS, ITEM_FIELDS, TOTAL_FIELDS, canonical, extract_json

# Extract function: (image, prompt, json_schema or None) -> Extraction
Extractor = Callable[[Image.Image, str, "dict | None"], object]

GSTIN_PATTERN = "^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$"
FIELD_ORDER = HEADER_FIELDS + ["items"] + TOTAL_FIELDS

NUM = {"type": "number"}
FIELD_SCHEMA = {
    "seller_name": {"type": "string"},
    "seller_gstin": {"type": "string", "pattern": GSTIN_PATTERN},
    "buyer_name": {"type": ["string", "null"]},
    "buyer_gstin": {"anyOf": [{"type": "string", "pattern": GSTIN_PATTERN}, {"type": "null"}]},
    "invoice_number": {"type": "string"},
    "invoice_date": {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
    "place_of_supply": {"type": "string", "pattern": "^[0-9]{2}$"},
    "items": {"type": "array", "minItems": 1, "items": {
        "type": "object", "additionalProperties": False, "required": ITEM_FIELDS,
        "properties": {"description": {"type": "string"}, "hsn": {"type": "string", "pattern": "^[0-9]{4,8}$"},
                       "qty": NUM, "rate": NUM, "gst_rate": NUM, "taxable_value": NUM}}},
    **{k: NUM for k in TOTAL_FIELDS},
}

FIELD_HINTS = {
    "seller_gstin": "A GSTIN has 15 characters: 2-digit state code, 5 letters, 4 digits, 1 letter, 1 digit or letter, "
                    "the letter Z, then a check character. Look for letter/digit confusions such as O/0, I/1, S/5, B/8.",
    "place_of_supply": "Place of supply is the 2-digit GST state code (for example 27 for Maharashtra, 29 for Karnataka).",
}
FIELD_HINTS["buyer_gstin"] = FIELD_HINTS["seller_gstin"]


# Fields whose checks only test consistency, not the value itself. The tax-regime check knows whether a supply is
# intra- or inter-state, but any other state code passes for an IGST invoice. On validation, 2 of 6 accepted re-asks
# swapped a flagged wrong place of supply for an unflagged wrong one (`20` -> `29`, true `08`). GSTINs (checksum),
# item maths and totals are pinned much more tightly, so a value that passes them is very likely right.
WEAKLY_CHECKED = {"place_of_supply", "invoice_date", "buyer_name", "seller_name", "invoice_number"}


def top_level(path: str) -> str:
    """'items[2].rate' -> 'items'; 'cgst' -> 'cgst'."""
    return re.split(r"[\[.]", path, maxsplit=1)[0]


def fields_to_reask(failed: list[checks.CheckResult]) -> list[str]:
    keys = {top_level(f) for c in failed for f in c.fields}
    return [k for k in FIELD_ORDER if k in keys]


def reask_schema(keys: list[str]) -> dict:
    return {"type": "object", "additionalProperties": False, "required": keys,
            "properties": {k: FIELD_SCHEMA[k] for k in keys}}


def reask_prompt(prev: dict, failed: list[checks.CheckResult], keys: list[str], mask: bool = False) -> str:
    """mask=True replaces the values being re-asked with "?" so the model has to re-read them instead of copying."""
    prev = canonical(prev)
    if mask:  # after canonical(), which expects real item dicts
        prev.update({k: "?" for k in keys})
    problems = "\n".join(f"- {c.message}" for c in failed if c.message)
    hints = "\n".join(dict.fromkeys(FIELD_HINTS[k] for k in keys if k in FIELD_HINTS))
    return ("You extracted this Indian GST invoice as:\n"
            f"{json.dumps(prev, ensure_ascii=False, separators=(',', ':'))}\n"
            f"These checks failed:\n{problems}\n"
            f"Look at the invoice image again and re-read only these fields: {', '.join(keys)}.\n"
            + (f"{hints}\n" if hints else "")
            + "Copy exactly what is printed; do not calculate values. "
            f"Output only a JSON object with exactly these keys: {', '.join(keys)}.")


@dataclass
class Reviewed:
    pred: dict | None                  # final answer shown to the user
    flags: dict[str, list[str]]        # field path -> reasons it is flagged
    first_pred: dict | None
    reasked: list[str] = field(default_factory=list)
    accepted: bool = False             # were the re-asked values kept?
    reask_text: str = ""
    n_fail_first: int = 0
    n_fail_final: int = 0
    seconds_reask: float = 0.0


def to_dict(r: Reviewed) -> dict:
    return {"pred": r.pred, "flags": r.flags, "first_pred": r.first_pred, "reasked": r.reasked, "accepted": r.accepted,
            "reask_text": r.reask_text, "n_fail_first": r.n_fail_first, "n_fail_final": r.n_fail_final,
            "seconds_reask": r.seconds_reask}


def flags_for(failed: list[checks.CheckResult]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in failed:
        for f in c.fields:
            out.setdefault(f, []).append(c.message or c.name)
    return out


def review(image: Image.Image, first: dict | None, extract: Extractor, *, today: date | None = None,
           mask: bool = False) -> Reviewed:
    """`first` is the model's first parsed answer. `extract(image, prompt, schema)` runs the same model again."""
    if first is None:  # unparseable first answer: nothing to check against; the whole invoice needs a human
        return Reviewed(pred=None, flags={"*": ["The model's answer could not be read as JSON"]}, first_pred=None)
    failed = checks.failures(first, today)
    if not failed:
        return Reviewed(pred=first, flags={}, first_pred=first)

    keys = fields_to_reask(failed)
    t0 = time.perf_counter()
    ex = extract(image, reask_prompt(first, failed, keys, mask), reask_schema(keys))
    dt = time.perf_counter() - t0
    answer = extract_json(ex.text) or {}
    candidate = dict(first)
    # Only the asked keys can change, and a value can't be dropped: some checks skip empty fields, so an answer of null
    # for a misread buyer GSTIN would pass them and turn a B2B invoice into an unflagged B2C one.
    candidate.update({k: answer[k] for k in keys if answer.get(k) is not None})
    failed_new = checks.failures(candidate, today)
    accepted = len(failed_new) < len(failed)
    final, final_failed = (candidate, failed_new) if accepted else (first, failed)
    flags = flags_for(final_failed)
    if accepted:  # a changed value that no strong check can confirm stays flagged for the user
        for k in keys:
            if k in WEAKLY_CHECKED and candidate.get(k) != first.get(k):
                flags.setdefault(k, []).append(
                    "Changed when the model re-read it; the GST checks can't confirm this value, please check it")
    return Reviewed(pred=final, flags=flags, first_pred=first, reasked=keys, accepted=accepted,
                    reask_text=ex.text, n_fail_first=len(failed), n_fail_final=len(final_failed), seconds_reask=dt)
