# Bahi — plan

> *Bahi* (बही) is the red cloth-bound ledger Indian shopkeepers keep their accounts in.

**What it is:** a private, fully offline app that reads photos and scans of Indian GST invoices
and turns them into a GST-ready spreadsheet. It uses a small vision-language model (VLM) that is
fine-tuned with LoRA and quantized on this Mac. No document ever leaves the device, and no paid
API is used.

**What it must prove (in order of importance):**

1. I can **train** a model: LoRA fine-tune of a small open VLM on invoice image → JSON.
2. I can **shrink** it for on-device use: quantize it and measure size, latency and accuracy before and after.
3. I can **ship** it: a local web app for dropping in invoices, reviewing and fixing fields, and exporting CSV/Excel.
4. I **don't blindly trust** it: deterministic GST checks, one constrained re-ask, then a flag for the user.

Evaluation is one supporting section, not the headline.

---

## 1. Hardware and constraints

| Item | Value | Consequence |
|---|---|---|
| Machine | Apple M5 Pro, 24 GB unified memory | No CUDA: no vLLM, bitsandbytes, flash-attention or Triton kernels |
| Python | System 3.9; project venv uses a user-local CPython 3.11 (uv-managed, no sudo) | Everything lives in `.venv/` |
| Budget | ₹0 | No paid APIs, no cloud GPUs |
| Privacy | Invoices are financial documents | Inference is local; real bills never go in training data or git |

## 2. Model choice

**Chosen: `Qwen/Qwen3-VL-2B-Instruct`** (Apache-2.0, ~2.1 B parameters, released Oct 2025).

| Candidate | Licence | Why / why not |
|---|---|---|
| **Qwen3-VL-2B-Instruct** | Apache-2.0 | ✅ Strong document OCR for its size; standard full attention, so it runs on PyTorch MPS with no custom kernels; official GGUF and llama.cpp (`mtmd`) support, so the quantization path is known; ~4.3 GB in bf16 leaves room on 24 GB for LoRA training. |
| Qwen3.5-2B / 0.8B (Feb 2026) | Apache-2.0 | Newer and natively multimodal, but its hybrid Gated-DeltaNet (linear attention) layers rely on Triton/CUDA kernels (`flash-linear-attention`, `causal-conv1d`) for speed. On MPS they fall back to slow pure-PyTorch loops, which is a training risk. **Stretch goal** once the main pipeline works. |
| Qwen2.5-VL-3B-Instruct | **Qwen Research License (non-commercial)** | ❌ Ruled out on licence: a product for shops can't build on it. (The 7B is Apache but too big to train here.) |
| SmolVLM-500M / SmolVLM2-2.2B | Apache-2.0 | Good fallback; weaker at dense document OCR. Kept as the "smaller is enough?" comparison if time allows. |
| granite-docling-258M | Apache-2.0 | Document → DocTags converter, not a key-value extractor; would need a second stage. |
| LFM2-VL-1.6B | LFM Open License (revenue cap) | ❌ Non-standard licence; avoided. |
| Florence-2 | MIT | Task-token model, not chat/JSON; would need a different training setup. |

Licences were checked on the Hugging Face model cards and `LICENSE` files on 2026-12-05 (see `DATA.md`).

## 3. Training approach

- **Framework: PyTorch + Hugging Face Transformers + PEFT on the MPS backend** (job postings ask for PyTorch).
  Fallback: Apple MLX (`mlx-vlm`) only if MPS training is impractical (OOM or > ~10 s/step), and the reason will be recorded here.
- **LoRA** (rank 16, α 32, dropout 0.05) on the language model's attention + MLP projections; vision tower frozen.
  *Why:* the vision encoder already reads text well; what the base model lacks is the GST-specific mapping
  (which number is the taxable value vs the total, HSN vs quantity, normalising dates and state codes).
  Freezing the vision tower also keeps memory low. An ablation that also adapts the vision→LLM merger is optional.
- **Loss only on the answer tokens** (prompt and image tokens masked with −100), so the model learns to output JSON, not to reproduce the prompt.
- **bf16 weights, gradient checkpointing, batch 1 with gradient accumulation** to fit 24 GB.
- **Image resolution capped** (`max_pixels`) so an A4 page becomes ~1 000 visual tokens. Chosen from the baseline's latency/accuracy trade-off.
- **Resumable runs:** checkpoint every N steps (LoRA weights + optimizer + RNG + step), `--resume` picks up the latest.
  Loss curves go to `runs/<name>/log.jsonl` and a PNG; wall-clock per run is recorded in `RESULTS.md`.
- **What was measured when setting this up (2026-12-06), and the decisions it forced:**
  - PyTorch/MPS training is practical, so **no MLX fallback is needed**: ~2.2–3 s per invoice (forward + backward,
    ~1 400–1 700 tokens), 17.4 M trainable parameters (0.81 % of 2.1 B).
  - **Gradient checkpointing is required.** Without it, activations push the 24 GB machine into swap and 3 steps
    took more than 10 minutes.
  - **The MPS caching allocator grows without bound** when every sample has a different sequence length
    (14 → 20 GB in 7 steps, then 10× slower steps from swapping). Calling `torch.mps.empty_cache()` after each micro-step keeps
    memory flat at ~5.2 GB between steps for about a 1–2 % speed cost. Allocator watermarks are also capped (0.9 / 0.7).
  - Other apps matter on a 24 GB unified-memory Mac. When the Docker VM (~8 GB) was busy, steps went from ~20 s to ~50 s.
  - Resume was tested by killing the real run after the step-25 checkpoint. It continued from step 25 with the same data order and LR;
    the redone step's loss differed by < 1 % because the GPU-side dropout RNG wasn't saved. It is saved now.
  - One epoch was enough: validation loss flattened from step 250 (0.0039) to 375 (0.0038), so no second epoch was run.
  - An **un-merged** PEFT adapter costs ~30 % decode speed at inference. Merging (`merge_and_unload`) removes it, so M4
    merges before quantizing.
- **M4 decisions (measured 2026-12-06):** llama.cpp GGUF rather than MLX, because it is the path the plan named and it
  worked first time (Qwen3-VL supported in release b13024). Only the language model is quantized; the vision encoder stays
  f16. Q8_0 is the app default (within noise of bf16, 1.6× faster); Q4_K_M is the low-memory option (−5 points, 2× faster).
  llama-server needs `--cache-ram 0`, or its prompt cache grows memory ~170 MB per invoice.
- **Output format:** one compact JSON object with a fixed key order (schema in `bahi/schema.py`). Dates as `YYYY-MM-DD`,
  place of supply as the 2-digit GST state code, money as numbers with 2 decimals.

## 4. Data plan (details and licences in `DATA.md`)

1. **Synthetic Indian GST invoices (main training source).** Generated with exact ground-truth JSON:
   - 6 layout templates (classic bordered table, modern band header, thermal receipt, two-box "Bill to / Ship to",
     handwritten bill book, compact service invoice) × many fonts, colours, column orders and label synonyms.
   - Realistic content: intra-state (CGST+SGST) vs inter-state (IGST), B2B and B2C, HSN/SAC codes with their usual GST
     rates, round-off, amount in words in the Indian numbering system, multiple date formats.
   - Degradations: skew, perspective (phone photo), blur, JPEG artefacts, noise, uneven lighting/shadows, paper tint,
     background around the page.
   - **GSTINs are fake but checksum-valid**, built from random PANs. Names and addresses are invented from word lists.
2. **CORD v2 (CC-BY-4.0)** — real receipt photos (Indonesian). *Optional* auxiliary data for photo robustness; its schema
   is mapped to line items only. Only used if synthetic-only training shows a clear real-photo gap.
3. **Real-photo test set (user's own bills, optional, later).** Redacted first with `bahi/tools/redact.py`;
   kept in `data/real/` which is git-ignored and **never used for training or tuning**.

**Splits:** `train` / `val` / `test` from disjoint random seeds, plus **`test_unseen`**: a template that is never shown in
training, to measure layout generalisation honestly. `val` is used for checkpoint selection; `test` and `test_unseen`
are only touched for final numbers.

## 5. Milestones (each runnable with one command, each tested with pytest)

| # | Milestone | Command | Done when |
|---|---|---|---|
| M0 | Plan, data/licence vetting | — | `PLAN.md`, `DATA.md` |
| M1 | Synthetic generator + gallery + GST checks | `make data` / `make gallery` | ground-truth JSON round-trips, all checks pass on synthetic GT, tests green |
| M2 | **Baseline**: un-fine-tuned model on held-out set | `make baseline` | per-field metrics + latency measured on this Mac |
| M3 | LoRA fine-tune (PyTorch/MPS), resumable, logged | `make train` | loss curve, val metrics improve over baseline |
| M4 | Merge + quantize (GGUF Q4_K_M / Q8_0 via llama.cpp; MLX 4-bit as alternative) | `make quantize` | size, latency/page, accuracy before vs after |
| M5 | Deterministic checks + constrained re-ask loop | `make test` | failed check → one re-ask → flagged field |
| M6 | Local web app (FastAPI on localhost): drop images/PDFs, review, edit, export CSV/XLSX (GSTR-1 B2B-style) | `make app` | end-to-end demo works offline |
| M7 | Real-photo test set tooling (redaction), final report | `make eval-real` | numbers on real bills if the user adds them. *As built:* `make redact` / `make real-labels` / `make eval-real`, REPORT.md; no real bills yet |

## 6. Measurements to collect (only report what was actually measured)

| Measurement | Base | LoRA (bf16) | LoRA + quantized |
|---|---|---|---|
| Per-field exact match and F1 (each header field, each line-item field) | ✓ | ✓ | ✓ |
| Line-item F1 (item counted correct only if every item field matches) | ✓ | ✓ | ✓ |
| Whole-invoice accuracy (every field right) | ✓ | ✓ | ✓ |
| JSON parse-failure rate | ✓ | ✓ | ✓ |
| Share of invoices passing all GST checks | ✓ | ✓ | ✓ |
| Latency per page (s), tokens/s, peak memory | ✓ | ✓ | ✓ |
| Model size on disk | ✓ | ✓ | ✓ |
| Training: wall-clock, s/step, peak memory, loss curve | | ✓ | |

Each on `test` (synthetic, seen templates), `test_unseen` (synthetic, unseen template), and `real` (if it exists).
Failure examples (image + predicted vs true JSON) are saved for every model.

## 7. Deterministic checks (M5)

| Check | Rule |
|---|---|
| GSTIN | 15 chars, `NN AAAAA9999A 9 Z 9` pattern, valid state code, mod-36 checksum |
| Line items | `qty × rate ≈ taxable_value` per item; Σ item taxable ≈ `taxable_total` |
| Tax regime | seller state (GSTIN prefix) == place of supply → CGST = SGST, IGST = 0; else IGST only |
| Tax amount | taxes ≈ Σ item taxable × item rate |
| Totals | `taxable_total + cgst + sgst + igst + round_off ≈ grand_total`, `|round_off| < 1` |
| Date | parses, not in the future, not before GST (2017-07-01) |

A failed check triggers **one** re-ask that shows the model its previous answer and the failed rule, constrained to
re-emit only the affected fields. If it still fails, the field is highlighted for the user. Checks never silently "fix" values.

*As built (M5, choices made on `val`):* the re-asked values are masked as `"?"` in the shown answer (showing them made the
model repeat itself: 0 fixes in 21 re-asks), the output is grammar-constrained by a JSON schema on llama.cpp, re-asked
values are kept only if fewer checks fail, and a changed value that only weak checks cover (place of supply, date, names,
invoice number) stays flagged. Added rule: seller GSTIN ≠ buyer GSTIN.

## 8. Non-goals (for now)

- Multi-page invoices (first page only, noted as a limitation).
- E-invoice QR decoding (a cheap, exact win for later: IRN QR codes carry signed invoice data).
- Any paid or cloud model. A free API tier for a ~100-invoice reference score is optional and needs the user's OK.
