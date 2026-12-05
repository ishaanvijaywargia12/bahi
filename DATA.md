# Data and licences

Everything that trains or evaluates Bahi, where it came from, and the licence that allows it.
Checked on **2026-12-05**. "Verified" means I read the licence on the source (model card / repo
licence file / GitHub licence API) on that date. Licences can change, so re-check before
redistributing anything.

## 1. Models

| Model | Role | Licence | Verified via | Status |
|---|---|---|---|---|
| `Qwen/Qwen3-VL-2B-Instruct` | Base model to fine-tune | Apache-2.0 | HF model card metadata | ✅ used |
| `Qwen/Qwen3-VL-2B-Instruct-GGUF` | Reference for the GGUF/llama.cpp path | Apache-2.0 | HF model card metadata | planned (M4) |
| `Qwen/Qwen3.5-2B`, `Qwen3.5-0.8B` | Possible later comparison | Apache-2.0 | HF model card metadata | not used yet (see PLAN §2) |
| `HuggingFaceTB/SmolVLM-500M-Instruct`, `SmolVLM2-2.2B-Instruct` | Possible smaller comparison | Apache-2.0 | HF model card metadata | not used yet |
| `Qwen/Qwen2.5-VL-3B-Instruct` | — | **Qwen Research License** (non-commercial) | `LICENSE` file in the repo | ❌ rejected |
| `LiquidAI/LFM2-VL-1.6B` | — | "other" (LFM Open License) | HF model card metadata | ❌ avoided |

## 2. Datasets

| Dataset | Licence | Verified via | Status | Notes |
|---|---|---|---|---|
| **Bahi synthetic invoices** (this repo) | Generated here; code is the project's | — | ✅ main train/val/test source | See §3 |
| **CORD v2** (`naver-clova-ix/cord-v2`, Clova AI) | CC-BY-4.0 | HF dataset card + GitHub licence API for `clovaai/cord` | ⏸ optional | Indonesian restaurant receipts. No GST fields, so at most it would supply line items (description/qty/price) for photo robustness. Attribution required if used. |
| **SROIE** (ICDAR 2019) | Unclear. The HF mirror `darentang/sroie` declares no licence; the official ICDAR RRC download sits behind a registration with its own terms, which I have not reviewed. | HF API | ❌ not used | Re-check the ICDAR terms before any use. |
| FUNSD, DocILE, Kaggle "Indian invoice" sets | Not reviewed | — | ❌ not used | Many are research-only or have no clear licence. Not needed for v1. |

## 3. Synthetic invoices: how they are made

Code: `bahi/synth/` (`content.py` → `render.py` → `augment.py`, driven by `build.py`).

**Content (ground truth first, then pixels).**
The ground-truth JSON is generated first and the image is drawn from it, so labels are exact by
construction. Unit tests check that every generated invoice passes all GST checks.

- **Parties:** company names are combined from word lists (e.g. "Shree" + "Patel" + "Traders" + "Pvt Ltd").
  Addresses use real city names and PIN-code prefixes, but invented shop numbers and streets.
  **No real business's data is used.**
- **GSTINs:** fake but checksum-valid: real state code + a *random* PAN-shaped string + entity number + `Z` +
  the mod-36 check character. Because the PAN is random, a GSTIN could by chance match a real registration.
  It is never paired with that business's name or address, so it carries no real information.
- **Items:** 38 goods/services groups with typical HSN/SAC codes and GST rates (0/3/5/12/18/28 %), and sometimes
  6- or 8-digit HSN extensions. Quantities and rates are random within plausible ranges.
- **Tax logic:** intra-state → CGST = SGST = rate/2 each; inter-state → IGST at the full rate. B2C invoices have no buyer GSTIN.
  70 % round to the rupee with a round-off line. Amount in words uses lakh/crore.
- **Dates:** 2019-04-01 to 2026-11-30, printed in 8 formats; the ground truth is always ISO `YYYY-MM-DD`.
- **Place of supply:** ground truth is the 2-digit state code; printed as "Karnataka (29)", "29-Karnataka",
  "Karnataka" and so on. On thermal receipts it is sometimes left out for intra-state sales; the ground truth is then the seller's
  state, which follows the GST default for over-the-counter sales and can be read from the GSTIN prefix.

**Presentation.**
- 6 layouts: `classic` (bordered table), `modern` (colour band and zebra rows), `thermal` (80 mm receipt, monospace),
  `billto` (Bill To / Ship To boxes, optional HSN tax summary, column order varies), `handwritten` (a pre-printed bill book
  filled in with handwriting-style fonts and jitter), `service` (letter style).
- Label synonyms ("Invoice No." / "Bill No." / "Inv. No."...), 12 print fonts, 3 mono fonts, 4 handwriting fonts, colours, logos.
- **Fonts are macOS system fonts**, used only to render images locally. Font licences cover the font software, not the
  rendered output. I still don't redistribute the font files, and the generator only runs on macOS for now.

**Capture degradations** (`augment.py`): `clean` 20 % (digital PDF), `scan` 35 % (rotation ±1.8°, grey, noise, JPEG 55–90),
`photo` 45 % (desk background, perspective warp, rotation ±4°, light gradient + vignette, soft shadow, colour cast,
blur, noise, tighter crop, JPEG 50–88).

**Splits** (`python -m bahi.synth.build`): each split uses its own seed range, so no invoice is shared between splits.

| Split | Size | Templates | Use |
|---|---|---|---|
| `train` | 3 000 | classic, modern, thermal, billto, handwritten | training |
| `val` | 200 | same 5 | checkpoint selection / early stopping |
| `test` | 300 | same 5 | final numbers only |
| `test_unseen` | 150 | **`service` only, never seen in training** | layout generalisation, final numbers only |

**Known limitations of synthetic data (stated honestly):** real invoices have stamps, signatures over text, folds,
carbon copies, multi-page layouts, regional-language text and stranger layouts than six templates can cover.
Synthetic accuracy is therefore an upper bound on real-world accuracy. The real-photo set (§4) is what measures the gap.

## 4. Real-photo test set (optional, user-provided)

- Lives in `data/real/`, which is **git-ignored**. It is never used for training, prompt tuning or checkpoint selection.
- Before an image goes in, personal data is redacted with `bahi/tools/redact.py` (M7). Redact at least: names of
  individuals, phone numbers, addresses, bank account/IFSC, and the buyer's GSTIN if the buyer is an individual.
  The evaluation then treats redacted fields as "not present".
- Labels are typed by hand into `data/real/labels.jsonl` in the same schema.
- Results on this set are reported separately and with the sample size, since it will be small.
