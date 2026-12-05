# Bahi

A private, fully offline app that reads photos and scans of Indian GST invoices and turns them into a
GST-ready spreadsheet, using a small vision-language model fine-tuned and quantized to run on a Mac.
Nothing leaves the device.

**Status:** M0–M2 done (plan, synthetic data, GST checks, baseline). Fine-tuning, quantization and the app come next.
See [PLAN.md](PLAN.md) for the roadmap, [DATA.md](DATA.md) for data and licences, [RESULTS.md](RESULTS.md) for measured numbers.

![sample gallery](docs/gallery/contact_sheet.jpg)

## Setup

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

## Commands

| Command | What it does |
|---|---|
| `make test` | unit tests (GSTIN checksum, generator invariants, GST checks, metrics) |
| `make gallery` | one sample per layout × capture mode → `docs/gallery/` |
| `make data` | synthetic dataset → `data/synth/` (resumable) |
| `make baseline` | un-fine-tuned Qwen3-VL-2B on held-out test sets → `runs/eval/base/` |

## Layout

```
bahi/gstin.py        GSTIN pattern, state codes, mod-36 checksum
bahi/schema.py       target JSON schema, prompt, output parsing and normalisation
bahi/checks.py       deterministic GST checks (GSTIN, item maths, CGST/SGST vs IGST, totals, date)
bahi/metrics.py      field-level exact match / F1, line-item alignment, whole-invoice accuracy
bahi/model.py        load model (+LoRA), fixed pixel budget, extraction
bahi/synth/          synthetic invoice generator: content -> render -> degrade -> build
scripts/evaluate.py  run + score a model on a split (resumable)
scripts/gallery.py   sample gallery
```
