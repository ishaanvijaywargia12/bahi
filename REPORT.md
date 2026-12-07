# Bahi: final report (M0–M7), 2026-12-07

Bahi reads a photo or scan of an Indian GST invoice and fills a GST-ready spreadsheet, fully offline on a Mac.
A 2-billion-parameter vision-language model (Qwen3-VL-2B-Instruct) was fine-tuned with LoRA, merged and quantized to run
through llama.cpp. Deterministic GST checks back it up, with one constrained re-ask before anything is flagged.
Each number below was measured in this repo; [RESULTS.md](RESULTS.md) has the full tables, commands and caveats.

**What the numbers are on.** All are on held-out **synthetic** invoices: `test` (n = 100, layouts seen in training)
and `test_unseen` (n = 50, a layout never seen in training). There are no real-photo numbers yet: the tooling for them
exists (M7, below), but no real invoices have been added. Until they are, nothing here shows how Bahi does on real bills.

## 1. Results

| Stage | `test` whole-invoice accuracy | `test_unseen` | Notes |
|---|---|---|---|
| Base Qwen3-VL-2B, same prompt | 0.03 | 0.04 | GST-check pass rate 0.05 |
| + LoRA r16 (PyTorch, bf16) | 0.69 | 0.70 | 0.8 % of parameters trained, 3.5 h of compute on MPS |
| merged → GGUF Q8_0 (llama.cpp) | 0.67 | 0.68 | 2.65 GB on disk, 4.6 s/page, 3.8 GB memory |
| Q8_0 + checks + one re-ask | **0.72** | **0.72** | fixed 5 + 2 invoices, broke 0 |

Whole-invoice accuracy means every header field, every total and every line item is right. It is a strict measure:
one wrong digit in one item fails the invoice.

**Trust (Q8_0 + re-ask, `test`):** 20 % of invoices are flagged for review and none of those is a false alarm.
8 % are wrong but unflagged ("silent errors"). Of the invoices left unflagged, 90 % are entirely right
(0.947 on `test_unseen`).

**Speed and size** (n = 10, back to back on a quiet machine, M-series Mac):

| Variant | s/page | tokens/s | memory (GB) | disk (GB) |
|---|---|---|---|---|
| base (PyTorch) | 10.1 | 53.7 | 5.35 | 4.26 |
| merged LoRA (PyTorch) | 7.3 | 54.2 | 5.40 | 4.26 |
| GGUF BF16 | 6.4 | 62.3 | 5.65 | 4.27 |
| GGUF Q8_0 (app default) | 4.6 | 86.8 | 3.81 | 2.65 |
| GGUF Q4_K_M | 3.6 | 109.2 | 3.04 | 1.93 |

## 2. Failure examples (from inspecting every failing invoice)

- **GSTIN misreads are the main remaining error** after fine-tuning (22 on `test`, 11 on `test_unseen`): `O`↔`0`,
  `I`↔`1`, `S`↔`5`, swapped neighbours (`ITT`→`TIT`), one dropped character. All 33 fail the mod-36 checksum, so the
  checks catch every one. The re-ask fixes some; the rest are flagged.
- **Digit slips in line items:** `811`→`81`, `2983.19`→`2083.19`, HSN `090249`→`09249`. Amount slips break the item
  maths and get flagged. HSN slips to another valid code (`996331`→`998331`) pass every check and are silent.
- **Silent errors on `test` + `test_unseen` (11, all inspected):**
  - 5 are a labelling bug in my generator ("Cash" printed vs `null` labelled), not the model.
  - 3 invoice numbers misread (free text, nothing to check against).
  - 2 HSN swaps to valid codes.
  - 1 rate off by 0.04 %, inside the rounding tolerance.
  - 1 re-ask copied the buyer's GSTIN into the seller field. A "seller ≠ buyer GSTIN" check was added after that
    run and is reported separately.
- **A re-ask can launder an error:** given a failed check, the model sometimes "fixed" the place of supply to another
  wrong code that passes. Rule added on `val`: a changed value that only weak checks cover stays flagged.

## 3. Design choices (and why)

| Choice | Why |
|---|---|
| Qwen3-VL-2B | Apache-2.0, small enough for a laptop, runs in llama.cpp with a vision projector. |
| Synthetic data with exact labels | Real invoices carry real businesses' data. The generator renders 6 layouts with scan/photo damage and checksum-valid fake GSTINs, so every label is exactly right. |
| A held-out unseen layout | Seen-layout accuracy can be template memorisation. `test_unseen` measures generalisation. |
| LoRA r16 on the language model only, vision frozen | 0.8 % of parameters fit in laptop memory. The errors were reading/formatting, not seeing. |
| Fixed pixel budget (1024 visual tokens) | Same image size for every model, so before/after comparisons are fair. |
| Merge before quantizing | An unmerged adapter decoded ~30 % slower. |
| Q8_0 as default, Q4_K_M optional | Q8 is within 2 points of full precision. Q4 is 5 points lower on `test` and 4 on unseen, but faster and smaller. |
| Checks never fix values | A silently "fixed" number is worse than a flagged one. The checks only report. |
| One re-ask, masked, grammar-constrained | Chosen on `val`, then frozen. Showing the old values led to 0 fixes in 21 re-asks; masking them and constraining the output with a JSON schema worked. Re-asked values are kept only if fewer checks fail. |
| Measure silent errors and false alarms | For a reviewer, "wrong and unflagged" is what costs money; accuracy alone hides it. |
| Localhost-only app with a custom header | Other websites in the same browser cannot upload, edit or delete. Page images are deleted on clear and on exit. |
| GSTR-2B / GSTR-1 export layout | One row per invoice per GST rate, like the portal, so the file can be matched against 2B. |

## 4. M7: real-photo test set (tooling built, no real invoices yet)

- `make redact` opens a local page (http://127.0.0.1:8001). You open a photo and draw boxes over everything that
  identifies a business:
  - **Replace** boxes print a fake value over a field the model reads. For a GSTIN, it is a checksum-valid fake that
    keeps the real state code, so CGST/SGST vs IGST still works. That field can still be scored.
  - **Black** boxes cover the rest (address, phone, bank details, signature, QR code). A blacked-out model field is
    left out of scoring for that invoice.
  - Only the redacted page is saved, as a PNG rebuilt from pixels, so no EXIF (GPS, time) survives. The original
    photo is never written to disk.
- You then complete each label draft (`data/real/real/drafts/<id>.json`) by hand and set `"done": true`.
- `make real-labels` builds the test set. It **refuses** a label in which a business name, GSTIN or invoice number
  was neither replaced nor blacked out (only fake values may sit in a label). It also warns when a label fails a GST
  check, which is usually a typing mistake.
- `make eval-real` scores Q8_0, first pass and then check → re-ask → flag, with the same metrics as above.
- `data/real/` is git-ignored, and a test asserts that nothing outside the redaction tool reads it. The set is for
  testing only, never training.
- **Checked:**
  - Unit and API tests (16).
  - The page driven in a browser with a generated test image.
  - A dry run of the whole `eval-real` path on 5 synthetic stand-ins, to prove the plumbing. That is not a result
    and is not reported as one.
- **Expect lower numbers on real bills.** Real bills differ from the synthetic ones: handwriting, thermal-paper fading,
  stamps over text, folds, multi-page bills, and layouts unlike the 6 templates. The unseen-layout split suggests
  layout alone is not fatal (0.70 vs 0.69), but real photos change much more than layout.

## 5. Limitations and next steps

- **No real-photo numbers.** This is the biggest gap. 20–30 redacted real bills would give a first estimate, with a
  wide error bar.
- First page only; HEIC isn't read (export as JPEG).
- Generator labelling bug ("Cash" vs `null` buyer). Fix it before any retrain. With n = 100 this alone costs about
  4 points on `test`.
- Possible cheap wins not built:
  - Decode the e-invoice QR code (signed, exact data).
  - Check HSN codes against item descriptions.
  - Check invoice numbers against the seller's earlier bills.
- The test sets are small (100 and 50), so differences of a few points are within noise.
