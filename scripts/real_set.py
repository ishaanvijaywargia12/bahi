"""Check hand-completed labels of the real-photo test set and build its labels.jsonl.

    python scripts/real_set.py            # check every draft, write data/real/real/labels.jsonl from the good ones

A draft (written by the redaction tool) joins the test set only when it is marked "done": true and has no errors.
Errors:
- a business name, GSTIN or invoice number that was neither replaced with a fake nor blacked out (privacy guard:
  only fake values may sit in a label);
- a required value missing (date, totals, every item's amount), or an empty item row.
Warnings (printed, not blocking): the label fails a GST check. Real bills do sometimes break a rule, but a failing
label is more often a typo, so look again before trusting it. Explain real exceptions in the draft's "notes".

This set is for testing only. Nothing in the training code reads data/real/.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bahi import checks  # noqa: E402
from bahi.schema import HEADER_FIELDS, ITEM_FIELDS, TOTAL_FIELDS, canonical  # noqa: E402
from bahi.tools.redact import IDENTIFYING  # noqa: E402

REQUIRED = ("invoice_date", "taxable_total", "grand_total")


def problems(d: dict, root: Path, today: date | None = None) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    t, ignore, replaced = d.get("target") or {}, set(d.get("ignore", [])), d.get("replaced", {})
    unknown = set(t) - set(HEADER_FIELDS + TOTAL_FIELDS + ["items"])
    if unknown:
        errors.append(f"unknown keys in target: {sorted(unknown)}")
    if not (root / d.get("image", "")).exists():
        errors.append(f"image {d.get('image')} not found")
    for f in IDENTIFYING:
        v = t.get(f)
        if v not in (None, "") and f not in ignore and replaced.get(f) != v:
            errors.append(f"{f} = {v!r} was not replaced with a fake value or blacked out")
    for f in REQUIRED:
        if t.get(f) is None and f not in ignore:
            errors.append(f"{f} is missing")
    items = t.get("items") or []
    if not items:
        errors.append("no items")
    for i, it in enumerate(items, 1):
        if all(it.get(f) is None for f in ITEM_FIELDS):
            errors.append(f"item {i} is empty")
        elif it.get("taxable_value") is None:
            errors.append(f"item {i}: taxable_value is missing")
    if not errors:
        warnings += [f"label fails GST check {c.name}: {c.message}"
                     for c in checks.failures(canonical(t), today=today or date.today())]
    return errors, warnings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real/real")
    a = ap.parse_args()
    root = Path(a.root)
    drafts = sorted((root / "drafts").glob("*.json")) if (root / "drafts").exists() else []
    if not drafts:
        raise SystemExit(f"No drafts in {root}/drafts. Redact photos first: make redact")
    rows, n_open = [], 0
    for p in drafts:
        d = json.loads(p.read_text())
        errors, warnings = problems(d, root)
        if not d.get("done"):
            n_open += 1
            print(f"{d['id']}: not marked done ({len(errors)} errors so far)")
            continue
        for e in errors:
            print(f"{d['id']}: ERROR {e}")
        for w in warnings:
            print(f"{d['id']}: warning {w}")
        if not errors:
            rows.append({k: d[k] for k in ("id", "image", "template", "capture", "ignore", "notes")}
                        | {"target": canonical(d["target"])})
    (root / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"\n{len(rows)} labels written to {root}/labels.jsonl; {n_open} drafts not done; "
          f"{len(drafts) - len(rows) - n_open} done but with errors")


if __name__ == "__main__":
    main()
