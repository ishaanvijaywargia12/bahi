# Bahi

A private, fully offline app that reads photos and scans of Indian GST invoices and turns them into a
GST-ready spreadsheet, using a small vision-language model fine-tuned and quantized to run on a Mac.
Nothing leaves the device.

**Status:** M0–M6 done.
- **Fine-tuned:** Qwen3-VL-2B with LoRA on PyTorch/MPS. Whole-invoice accuracy went from 3 % to 69 %.
- **Quantized:** 8-bit GGUF with llama.cpp: 4.6 s per page, 3.8 GB of memory.
- **Checked:** the GST checks plus one constrained re-ask reach 72 %, with zero false alarms.
- **Shipped:** a local web app for review and export.

M7 (real-photo test set) is next. See [PLAN.md](PLAN.md) for the roadmap, [DATA.md](DATA.md) for data and licences,
and [RESULTS.md](RESULTS.md) for every measured number and its caveats.

![sample gallery](docs/gallery/contact_sheet.jpg)

## Setup

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
make quantize   # merge the LoRA adapter, build llama.cpp into third_party/, write models/gguf/*.gguf
make app        # http://127.0.0.1:8000
```

## Commands

| Command | What it does |
|---|---|
| `make test` | unit tests (GSTIN checksum, generator, GST checks, metrics, training, re-ask, app, export) |
| `make gallery` | one sample per layout × capture mode → `docs/gallery/` |
| `make data` | synthetic dataset → `data/synth/` (resumable) |
| `make baseline` | un-fine-tuned Qwen3-VL-2B on held-out test sets → `runs/eval/base/` |
| `make train` | LoRA fine-tune on MPS (resumable) + loss plot → `runs/lora-r16/` |
| `make eval-lora` | fine-tuned model on the same held-out sets, compared with the baseline |
| `make quantize` | merge → GGUF BF16 → Q8_0 / Q4_K_M (llama.cpp built locally, nothing system-wide) |
| `make eval-quant` | quantized models through llama.cpp on the held-out sets |
| `make review` | check → one constrained re-ask → flag, scored for accuracy, silent errors and false alarms |
| `make app` | the offline web app (`MODEL=q4 make app` for the smaller model) |

## Layout

```
bahi/gstin.py         GSTIN pattern, state codes, mod-36 checksum
bahi/schema.py        target JSON schema, prompt, output parsing and normalisation
bahi/checks.py        deterministic GST checks (GSTIN, item maths, CGST/SGST vs IGST, totals, date)
bahi/metrics.py       field-level exact match / F1, line-item alignment, whole-invoice accuracy
bahi/model.py         PyTorch path: load model (+LoRA), fixed pixel budget, extraction
bahi/train.py         LoRA fine-tune on MPS: answer-only loss, resumable checkpoints, logging
bahi/gguf_runtime.py  llama.cpp path: localhost llama-server, same prompt/pixels, JSON-schema constrained output
bahi/review.py        check -> one constrained re-ask -> flag
bahi/app/             FastAPI app: engine (queue, worker), export (GSTR-2B / GSTR-1 layouts), static UI
bahi/synth/           synthetic invoice generator: content -> render -> degrade -> build
scripts/              evaluate, compare, latency, merge, quantize.sh, eval_review, plot_loss, gallery
```
