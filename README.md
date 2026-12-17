# Bahi

Offline extraction of Indian GST invoices: a 2B-parameter vision-language model (Qwen3-VL-2B), fine-tuned with
LoRA and quantized to run on a laptop, reads a photo or scan of a bill and fills a GST-ready spreadsheet. GST rules
check every answer, and whatever fails them is flagged for a person instead of being silently "fixed". On synthetic
test invoices, 8% were still wrong with nothing flagged.

[![ci](https://github.com/ishaanvijaywargia12/bahi/actions/workflows/ci.yml/badge.svg)](https://github.com/ishaanvijaywargia12/bahi/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-MPS-orange)
![llama.cpp](https://img.shields.io/badge/llama.cpp-GGUF-informational) ![tests](https://img.shields.io/badge/tests-454%20pytest-informational)

> **Read this first: every number below is on held-out SYNTHETIC invoices** (`test`, n = 100, layouts seen in
> training; `test_unseen`, n = 50, a layout never seen in training). Tooling to redact and score real invoice photos
> is built and tested, but **no real invoices have been measured yet**, so nothing here shows how Bahi does on real
> bills. Expect lower numbers there.

## Highlights

- **Whole-invoice accuracy 3% to 69%** after LoRA fine-tuning (every header field, total and line item right), and
  **4% to 70% on the unseen layout**.
- **GST-rule pass rate 5% to 76%**, training 0.8% of the parameters in 3.5 h of compute on an Apple-silicon laptop.
- **8-bit GGUF via llama.cpp: 4.3 to 2.7 GB on disk, 7.3 to 4.6 s per page**, within 2 points of full-precision
  accuracy. Of that 1.6x, quantizing gives 1.4x (6.4 to 4.6 s inside llama.cpp) and changing runtime gives the rest.
- **Check, then one grammar-constrained re-ask: fixed 5 of 33 wrong invoices, broke none, 0 false alarms**;
  90% of the invoices it leaves unflagged are entirely correct.

![one sample per layout and capture mode](docs/gallery/contact_sheet.jpg)

## What it does

1. **Synthetic data engine** (`bahi/synth/`): renders GST invoices in 6 layouts (classic, modern, bill-to, thermal,
   handwritten, service) and 3 capture modes (clean, scan, phone photo), each with exact ground-truth JSON and
   checksum-valid fake GSTINs. Real invoices carry real businesses' data, so training uses none.
2. **Fine-tuning** (`bahi/train.py`): LoRA r16 on the language model of Qwen3-VL-2B-Instruct, vision tower frozen,
   loss on answer tokens only, resumable checkpoints, on PyTorch MPS.
3. **Shrinking** (`scripts/merge.py`, `scripts/quantize.sh`): merge the adapter, convert to GGUF, quantize to Q8_0
   and Q4_K_M with a pinned llama.cpp release built locally.
4. **Checking** (`bahi/checks.py`, `bahi/review.py`): deterministic GST checks (GSTIN mod-36 checksum, line-item
   maths, CGST+SGST vs IGST by place of supply, totals, date). If any fail, the model is asked once more for only
   those fields, with a JSON schema constraining the output. Whatever still fails is flagged with a reason.
5. **App** (`bahi/app/`): a FastAPI page on 127.0.0.1 to drop in JPG/PNG/PDF files, review flagged fields next to
   the image, and export Excel or CSV in GSTR-2B (purchases) or GSTR-1 B2B (sales) layout.

## Architecture

```mermaid
flowchart LR
    subgraph build ["Build time"]
        GEN["Synthetic generator<br/>6 layouts x clean, scan, photo"]
        TRAIN["LoRA fine-tune<br/>PyTorch + PEFT on MPS"]
        MERGE["Merge adapter"]
        QUANT["llama.cpp convert + quantize<br/>GGUF Q8_0 / Q4_K_M"]
        EVAL["Evaluator<br/>field F1, whole-invoice accuracy"]
    end
    subgraph app ["Offline app on 127.0.0.1"]
        UP["Upload<br/>JPG, PNG, PDF"]
        LS["llama-server<br/>Q8_0 + f16 vision encoder"]
        CHK["GST checks"]
        RE["One re-ask<br/>masked fields, JSON-schema grammar"]
        REV["Review UI<br/>flagged fields"]
        EXP["Export<br/>GSTR-2B / GSTR-1 Excel, CSV"]
    end
    GEN --> TRAIN --> MERGE --> QUANT
    GEN -->|"held-out test, test_unseen"| EVAL
    QUANT --> LS
    UP --> LS --> CHK
    CHK -->|"a check fails"| RE --> CHK
    CHK -->|"pass, or still failing = flag"| REV --> EXP
```

Design decisions:

- **A held-out unseen layout.** Seen-layout accuracy can be template memorisation; `test_unseen` (the `service`
  layout, never used in training) measures generalisation. It scored 0.70 vs 0.69 on seen layouts.
- **Fixed pixel budget (about 1,024 visual tokens) and greedy decoding everywhere**, so base, fine-tuned and
  quantized models are compared on identical inputs.
- **Merge before quantizing.** An un-merged PEFT adapter decoded about 30% slower; merging removes that cost.
  Only the language model is quantized; the vision encoder stays f16 because it does the reading that GSTIN
  errors come from.
- **Checks never change values.** A silently "fixed" number is worse than a flagged one, so code only reports;
  every value shown was read by the model or typed by the user.
- **The re-ask policy was chosen on `val`, then frozen.** Showing the model its previous values fixed 0 of 21
  re-asks; masking them and constraining output with a JSON schema worked.
- **Silent errors and false alarms are measured**, not just accuracy, because "wrong and unflagged" is what costs
  a reviewer money.

## Results

Measured on an Apple M5 Pro (24 GB). Full tables, commands and caveats: [RESULTS.md](RESULTS.md); summary and
failure analysis: [REPORT.md](REPORT.md). Raw outputs are written to `runs/` (git-ignored; the commands regenerate
them).

**Accuracy, held-out synthetic sets** (`make baseline`, `make eval-lora`, `make eval-quant`, `make review`):

| Stage | `test` whole-invoice (n=100) | `test_unseen` (n=50) | Passes all GST checks, `test` / unseen |
|---|---|---|---|
| Base Qwen3-VL-2B, same prompt | 0.03 | 0.04 | 0.05 / 0.06 |
| + LoRA r16 (PyTorch bf16) | 0.69 | 0.70 | 0.76 / 0.76 |
| Merged, GGUF Q8_0 (app default) | 0.67 | 0.68 | 0.75 / 0.70 |
| Merged, GGUF Q4_K_M | 0.64 | 0.66 | 0.72 / 0.72 |
| Q8_0 + checks + one re-ask | **0.72** | **0.72** | |

Line-item F1 went from 0.764 to 0.984 on `test`. Whole-invoice accuracy is strict: one wrong digit in one item
fails the invoice.

**Trust, Q8_0 + re-ask** (policy frozen on `val` before these runs):

| | `test` | `test_unseen` |
|---|---|---|
| Invoices fixed / broken by the re-ask | 5 / 0 | 2 / 0 |
| Flagged for review | 20% | 22% |
| False alarms (right but flagged) | 0 | 0 |
| Silent errors (wrong, nothing flagged) | 8% | 6% |
| Accuracy of unflagged invoices | 0.90 | 0.92 |

**Speed and size** (`python scripts/latency.py --n 10`, same 10 invoices, one untimed warm-up, back to back):

| Variant | s / page | decode tok/s | memory (GB) | on disk (GB) |
|---|---|---|---|---|
| Base (PyTorch MPS, bf16) | 10.1 | 53.7 | 5.35 | 4.26 |
| LoRA merged (PyTorch MPS, bf16) | 7.3 | 54.2 | 5.40 | 4.26 |
| GGUF Q8_0 | 4.6 | 86.8 | 3.81 | 2.65 |
| GGUF Q4_K_M | 3.6 | 109.2 | 3.04 | 1.93 |

**Training cost:** 17.4M trainable parameters (0.81%), 375 optimizer steps over 3,000 invoices, 3.5 h summed
step time (the trainer's wall clock was 11.5 h because of one unexplained stall), flat 5.2 GB MPS memory, 70 MB
adapter. Loss curve: [docs/loss_lora-r16.png](docs/loss_lora-r16.png); config:
[docs/train_config_lora-r16.json](docs/train_config_lora-r16.json).

What the failure analysis found (every failing invoice inspected, details in [REPORT.md](REPORT.md)):

- **GSTIN misreads are the main remaining error** (22 on `test`, 11 on `test_unseen`: `O`/`0`, `I`/`1`, `S`/`5`,
  swapped neighbours). All 33 fail the mod-36 checksum, so the checks catch every one.
- **5 of the 11 silent errors are a labelling bug in the generator**, not the model: a "Cash" placeholder printed
  on the page while the label is `null`. The scoring was not changed after seeing this; the reported 0.69 stands.
- **A re-ask can launder an error**: it sometimes replaced a wrong place of supply with another wrong code that
  passes. Rule added on `val`: a changed value that only weak checks cover stays flagged.
- **Q4_K_M costs about 4-5 points**, mostly single-character GSTIN misreads; Q8_0 is within the runtime noise
  floor (the unquantized BF16 GGUF already differs from PyTorch on 9% of invoices).
- A `gstins_distinct` check was added after the test run; its effect on unseen data is reported separately in
  [RESULTS.md](RESULTS.md) and is not part of the tables above.

## Quickstart

Built and measured on an Apple-silicon Mac: training and the PyTorch path use MPS (CPU fallback only), and
`make quantize` builds llama.cpp with Metal. Needs a Mac with Apple silicon, Python 3.11, git and [uv](https://docs.astral.sh/uv/). The base model is downloaded from Hugging Face on first use; after that, inference runs offline.

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
make test        # unit tests
make gallery     # one sample per layout x capture mode -> docs/gallery/
```

Trained weights are not in the repo (`runs/` and `models/` are git-ignored), so the full pipeline is:

```bash
make data        # synthetic dataset -> data/synth/ (3,650 images; resumable)
make baseline    # un-fine-tuned model on the held-out sets
make train       # LoRA fine-tune on MPS (resumable) + loss plot -> runs/lora-r16/
make eval-lora   # fine-tuned model on the same held-out sets, compared with the baseline
make quantize    # merge -> GGUF BF16 -> Q8_0 / Q4_K_M (builds llama.cpp into third_party/)
make eval-quant  # quantized models through llama.cpp
make review      # check -> one constrained re-ask -> flag, scored for silent errors and false alarms
make app         # http://127.0.0.1:8000  (MODEL=q4 make app for the smaller model)
```

Real-photo test set (tooling only; no results yet):

```bash
make redact       # local page on http://127.0.0.1:8001: replace names/GSTINs with fakes, black out the rest, no EXIF
make real-labels  # build the set from hand-completed labels; refuses unredacted names, GSTINs, invoice numbers
make eval-real    # Q8_0 + checks + re-ask on the real set
```

No API keys or environment variables are required.

## Tests

```bash
make test   # .venv/bin/python -m pytest -q
```

454 tests pass in about 35 s on an M5 Pro (run 2026-12-17). They cover the GSTIN checksum, the generator, GST
checks, metrics, the training loop, the llama.cpp runtime, the re-ask policy, the app (with a fake model, no GPU)
including its localhost guards and exports, and the redaction tool. No test loads model weights; the training
tests use the cached Qwen processor and skip if it is not downloaded.

## Tech stack

| Area | Tools |
|---|---|
| Model | Qwen3-VL-2B-Instruct (Apache-2.0) |
| Training | PyTorch (MPS), Hugging Face Transformers, PEFT (LoRA), Accelerate |
| Quantization and inference | llama.cpp (pinned release, Metal), GGUF Q8_0 / Q4_K_M, JSON-schema constrained decoding |
| Data | Pillow, NumPy (rendering, scan and photo degradation) |
| App | FastAPI, Uvicorn, plain HTML/JS, openpyxl, pypdfium2 |
| Tests | pytest |

## Limitations

- **No real-photo numbers.** All accuracy, trust and failure figures come from synthetic invoices. Real bills add
  handwriting, faded thermal paper, stamps, folds, multi-page bills and layouts unlike the 6 templates.
- **What the checks can't see.** Changing one digit at a time in the 450 correct test labels: GSTIN errors are caught
  100% of the time, totals 96%, item values 77%, item rates 63%, dates 54%, and HSN codes and invoice numbers 0%.
- **The checks know only what the generator prints.** A correct bill with a discount, cess or freight line fails them,
  and "unseen layout" means a new layout with the same 97 item descriptions, not new vocabulary.
- **Long bills.** Training stops at 8 items. Clean renders with 25 items came back complete; at 35 and 45 every row came
  back but some values were wrong, and the checks flagged them.
- **Small test sets** (100 and 50): each invoice is 1 or 2 points, so differences of a few points are noise.
  Latency is n = 10 on one machine in one sitting.
- **Known generator bug** ("Cash" printed vs `null` labelled) costs about 4 points on `test`; it should be fixed
  before any retrain.
- First page of a PDF only; HEIC photos are rejected rather than converted. Drag-and-drop from Finder was not
  tested by hand (uploads were tested through the same API endpoint).
- Built and measured only on Apple silicon. CI runs on Linux, so it skips 11 tests: 8 that draw
  invoices with macOS fonts and 3 that need the model files. `make test` on a Mac runs the font tests.

## Repository layout

```
bahi/gstin.py         GSTIN pattern, state codes, mod-36 checksum
bahi/schema.py        target JSON schema, prompt, output parsing
bahi/checks.py        deterministic GST checks
bahi/metrics.py       field exact match / F1, line-item alignment, whole-invoice accuracy
bahi/model.py         PyTorch path: model (+LoRA), fixed pixel budget, extraction
bahi/train.py         LoRA fine-tune on MPS
bahi/gguf_runtime.py  llama.cpp path: localhost llama-server, schema-constrained output
bahi/review.py        check -> one constrained re-ask -> flag
bahi/synth/           synthetic invoice generator
bahi/app/             FastAPI app, export, static UI
bahi/tools/redact.py  redaction tool for the real-photo test set
scripts/              evaluate, compare, latency, merge, quantize.sh, eval_review, real_set, plot_loss, gallery
```

More: [REPORT.md](REPORT.md) (final report), [RESULTS.md](RESULTS.md) (every measurement),
[PLAN.md](PLAN.md) (roadmap), [DATA.md](DATA.md) (data sources and licences).
