# Results

Only numbers that were measured on this machine (Apple M5 Pro, 24 GB) are reported. Raw outputs:
`runs/eval/<model>/<split>/{predictions.jsonl, metrics.json, failures.json}` (git-ignored; regenerate with the commands shown).

## M2: Baseline (un-fine-tuned `Qwen/Qwen3-VL-2B-Instruct`), measured 2026-12-05

Setup: PyTorch 2.15 MPS, bf16, greedy decoding, the fixed prompt in `bahi/schema.py`, images resized to ≤ 1 048 576 px
(≈ 1 000 visual tokens), max 1 200 new tokens. Command: `make baseline`.
Subsets: the first 100 of `test` (seen layouts) and the first 50 of `test_unseen` (the `service` layout, never used for training).

| Metric | `test` (n=100) | `test_unseen` (n=50) |
|---|---|---|
| **Whole-invoice accuracy** (every field and item right) | **0.03** | **0.04** |
| Line-item F1 (item counts only if all 6 fields match) | 0.764 | 0.913 |
| Mean exact match over 13 header + total fields | 0.793 | 0.743 |
| Invoices whose prediction passes all GST checks | 0.05 | 0.06 |
| JSON parse failures | 0.00 | 0.02 |
| Latency per page, mean / median (s) | 9.2 / 8.9 | 8.7 / 8.5 |
| Decode throughput (tokens/s) | 53.8 | 56.1 |

Per-field exact match:

| Field | test | test_unseen | | Field | test | test_unseen |
|---|---|---|---|---|---|---|
| seller_name | 0.98 | 0.98 | | item.description | 0.955 | 0.943 |
| **seller_gstin** | **0.42** | **0.48** | | item.hsn | 0.946 | 0.932 |
| buyer_name | 0.86 | 0.88 | | item.qty | 0.972 | 0.974 |
| **buyer_gstin** | **0.57** | **0.54** | | item.rate | 0.960 | 0.953 |
| invoice_number | 0.92 | 0.94 | | item.gst_rate | 0.871 | 0.969 |
| invoice_date | 0.96 | 0.96 | | item.taxable_value | 0.967 | 0.969 |
| **place_of_supply** | **0.47** | **0.58** | | | | |
| taxable_total | 0.75 | 0.62 | | | | |
| cgst / sgst / igst | 0.82 / 0.87 / 0.86 | 0.58 / 0.68 / 0.68 | | | | |
| round_off | 0.88 | 0.82 | | | | |
| grand_total | 0.95 | 0.92 | | | | |

Other measurements:
- Weights on disk (bf16 safetensors): **4.26 GB**. Model load: 8.2 s.
- MPS driver memory after two pages in a smoke test: 4.9 GB. *The eval runs' own peak memory was lost when I re-scored them
  after a metric bug fix (below). The script now keeps it.*
- **Caveat on latency:** the baseline ran while the training split was being generated on the CPU, so latencies may be
  slightly pessimistic. Latency will be re-measured on an idle machine for the base vs fine-tuned vs quantized table.

### What the base model gets wrong (from `failures.json` and a per-error breakdown)

1. **GSTINs (42 % right).** It reads them, but makes OCR confusions in fixed-format positions: `Z` → `2` (the 14th char is
   always `Z`), `O` ↔ `0`, `S` → `5`, `I` ↔ `1`, plus dropped characters (12 of 58 wrong seller GSTINs had the wrong length).
   All 149 wrong non-null GSTINs (seller + buyer, both splits) fail the mod-36 checksum, so the deterministic check catches every one; none was a valid-but-different GSTIN.
2. **Place of supply (47 %).** It returns state abbreviations (`"AP"`, `"KA"`) or the wrong code instead of the 2-digit GST code.
   This is domain knowledge that fine-tuning should teach.
3. **Taxable total vs grand total (75 %).** In 2 of the 5 wrong cases I inspected it copied the grand total into `taxable_total`; the others were misreads.
4. **Tax regime (CGST/SGST/IGST 58–87 %).** It sometimes fills CGST/SGST on inter-state invoices.
5. Line items themselves are mostly right (item fields 93–97 %), but with 4–5 items per invoice one slip anywhere fails the item.

So the base model is a capable reader that doesn't know GST conventions. That is the gap LoRA fine-tuning (M3) targets,
and the checksum + regime checks (M5) target the residual OCR errors.

### Bug found and fixed during the baseline
The first scoring pass reported `item.gst_rate` = 0.000. Item fields were scored under the key `item.gst_rate`, which skipped
the numeric normaliser, so `18` ≠ `18.0`. Fixed in `bahi/metrics.py` with a regression test
(`test_item_numbers_compare_numerically`), and both splits were re-scored from the cached predictions (no re-inference).

## Data generation
- 3 650 images (train 3 000, val 200, test 300, test_unseen 150): 969 MB on disk at ≤ 1 600 px, JPEG q90.
