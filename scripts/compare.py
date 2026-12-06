"""Markdown comparison of evaluated models, read straight from runs/eval/*/<split>/metrics.json.

    python scripts/compare.py --split test base lora-r16
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("names", nargs="+")
a = ap.parse_args()

ms = {n: json.loads((Path("runs/eval") / n / a.split / "metrics.json").read_text()) for n in a.names}
ns = {m["n_invoices"] for m in ms.values()}
assert len(ns) == 1, f"different sample sizes {ns}: compare like with like"

rows = [
    ("Whole-invoice accuracy", lambda m: m["whole_invoice_accuracy"]),
    ("Line-item F1", lambda m: m["items"]["f1"]),
    ("Mean header/total exact match", lambda m: m["header_mean_exact_match"]),
    ("Passes all GST checks", lambda m: m["passes_all_gst_checks"]),
    ("JSON parse failures", lambda m: m["json_parse_failure_rate"]),
    ("Latency mean (s/page)", lambda m: m["latency_s"]["mean"]),
    ("Output tokens/s", lambda m: m["decode_tokens_per_s"]),
]
fields = sorted(next(iter(ms.values()))["fields"])
print(f"Split `{a.split}`, n = {ns.pop()}\n")
print("| Metric | " + " | ".join(a.names) + " |")
print("|---|" + "---|" * len(a.names))
for label, f in rows:
    print(f"| {label} | " + " | ".join(f"{f(m):.3f}" if f(m) < 10 else f"{f(m):.1f}" for m in ms.values()) + " |")
print("\n| Field exact match | " + " | ".join(a.names) + " |")
print("|---|" + "---|" * len(a.names))
for k in fields:
    print(f"| {k} | " + " | ".join(f"{m['fields'][k]['exact_match']:.3f}" for m in ms.values()) + " |")
