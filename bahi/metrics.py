"""Field-level evaluation of predicted vs ground-truth invoices.

Definitions (per field, over a set of invoices):
  correct  prediction equals truth after normalisation (both null counts as correct)
  TP       truth is non-null and prediction is correct
  FP       prediction is non-null and wrong (includes predicting a value where truth is null)
  FN       truth is non-null and prediction is wrong or missing
  exact match = correct / N;  precision = TP/(TP+FP);  recall = TP/(TP+FN);  F1 as usual.

Line items: predicted items are aligned to true items greedily by best field agreement
(order-independent). An item is "fully correct" only if every item field matches.
Item precision/recall/F1 are over fully-correct items. Whole-invoice accuracy requires every
header field, every total and every item (with no extra or missing items) to be correct.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from bahi.schema import (HEADER_FIELDS, ITEM_FIELDS, MONEY_FIELDS, TOTAL_FIELDS, norm_code, norm_date, norm_num,
                         norm_state, norm_str)

CODE_FIELDS = {"seller_gstin", "buyer_gstin", "invoice_number", "hsn"}
NUM_FIELDS = MONEY_FIELDS | {"qty", "gst_rate"}


def norm_field(name: str, v: Any) -> Any:
    if name in CODE_FIELDS:
        return norm_code(v)
    if name == "invoice_date":
        return norm_date(v)
    if name == "place_of_supply":
        return norm_state(v)
    if name in NUM_FIELDS:
        return norm_num(v)
    return norm_str(v)


def field_equal(name: str, pred: Any, true: Any) -> bool:
    p, t = norm_field(name, pred), norm_field(name, true)
    if name in NUM_FIELDS:
        # taxes/round-off of 0 are often left out by models; treat missing == 0 for those
        if name in ("cgst", "sgst", "igst", "round_off"):
            p, t = p or 0.0, t or 0.0
        if p is None or t is None:
            return p is t
        return abs(p - t) <= 0.011
    return p == t


def _item_score(p: dict, t: dict) -> int:
    """Number of item fields that agree (used only to align predicted to true items)."""
    return sum(field_equal(f, p.get(f), t.get(f)) for f in ITEM_FIELDS)


def align_items(pred: list[dict], true: list[dict]) -> list[tuple[dict | None, dict | None]]:
    """Greedy max-agreement alignment. Returns (pred, true) pairs; unmatched get None."""
    pairs = sorted(((_item_score(p, t), i, j) for i, p in enumerate(pred) for j, t in enumerate(true)),
                   reverse=True)
    used_p, used_t, out = set(), set(), []
    for score, i, j in pairs:
        if score == 0 or i in used_p or j in used_t:
            continue
        used_p.add(i); used_t.add(j)
        out.append((pred[i], true[j]))
    out += [(p, None) for i, p in enumerate(pred) if i not in used_p]
    out += [(None, t) for j, t in enumerate(true) if j not in used_t]
    return out


class Scorer:
    def __init__(self) -> None:
        self.c: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.n_inv = 0
        self.n_whole = 0
        self.n_parse_fail = 0
        self.item = defaultdict(int)

    def _count(self, key: str, pred: Any, true: Any) -> bool:
        name = key.removeprefix("item.")  # item fields share the normalisers of their base name
        ok = field_equal(name, pred, true)
        c = self.c[key]
        c["n"] += 1
        c["correct"] += ok
        p_null = norm_field(name, pred) in (None, "")
        t_null = norm_field(name, true) in (None, "")
        if name in ("cgst", "sgst", "igst", "round_off"):
            p_null = p_null or norm_num(pred) == 0
            t_null = t_null or norm_num(true) == 0
        if not t_null and ok:
            c["tp"] += 1
        if not p_null and not ok:
            c["fp"] += 1
        if not t_null and not ok:
            c["fn"] += 1
        return ok

    def add(self, pred: dict | None, true: dict, ignore: Iterable[str] = ()) -> dict[str, Any]:
        """Score one invoice. Returns per-invoice detail (useful for failure examples).
        `ignore`: header/total fields left out for this invoice (real photos where the value was blacked out)."""
        self.n_inv += 1
        if pred is None:
            self.n_parse_fail += 1
            pred = {}
        wrong = []
        for f in HEADER_FIELDS + TOTAL_FIELDS:
            if f in ignore:
                continue
            if not self._count(f, pred.get(f), true.get(f)):
                wrong.append(f)
        pi = [x for x in (pred.get("items") or []) if isinstance(x, dict)]
        ti = true.get("items") or []
        items_ok = True
        for p, t in align_items(pi, ti):
            if t is not None:
                self.item["true"] += 1
            if p is not None:
                self.item["pred"] += 1
            full = p is not None and t is not None
            for f in ITEM_FIELDS:
                ok = self._count("item." + f, (p or {}).get(f), (t or {}).get(f)) if t is not None else False
                full = full and ok
            if full:
                self.item["tp"] += 1
            else:
                items_ok = False
                wrong.append("items")
        whole = not wrong and items_ok
        self.n_whole += whole
        return {"whole_correct": whole, "wrong_fields": sorted(set(wrong))}

    def summary(self) -> dict[str, Any]:
        fields = {}
        for name, c in self.c.items():
            prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
            rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            fields[name] = {"exact_match": c["correct"] / c["n"], "precision": prec, "recall": rec, "f1": f1,
                            "n": c["n"]}
        ip = self.item["tp"] / self.item["pred"] if self.item["pred"] else 0.0
        ir = self.item["tp"] / self.item["true"] if self.item["true"] else 0.0
        return {
            "n_invoices": self.n_inv,
            "whole_invoice_accuracy": self.n_whole / self.n_inv if self.n_inv else 0.0,
            "json_parse_failure_rate": self.n_parse_fail / self.n_inv if self.n_inv else 0.0,
            "items": {"precision": ip, "recall": ir, "f1": 2 * ip * ir / (ip + ir) if ip + ir else 0.0,
                      "n_true": self.item["true"], "n_pred": self.item["pred"]},
            "header_mean_exact_match": sum(fields[f]["exact_match"] for f in HEADER_FIELDS + TOTAL_FIELDS
                                           if f in fields) / max(1, len(HEADER_FIELDS + TOTAL_FIELDS)),
            "fields": fields,
        }
