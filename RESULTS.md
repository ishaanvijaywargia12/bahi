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

## M3: LoRA fine-tune (`lora-r16`), trained 2026-12-05/06, evaluated 2026-12-06

Setup: `make train`. LoRA r 16, α 32, dropout 0.05 on the language model's q/k/v/o/gate/up/down projections; vision
tower frozen; 17.4 M trainable parameters (0.81 %). 3 000 synthetic training invoices (5 layouts; `service` held out),
1 epoch = 375 optimizer steps of 8 invoices, AdamW lr 2e-4, 20-step warm-up then cosine decay, loss on answer tokens only.
Full config: `docs/train_config_lora-r16.json`. Evaluated checkpoint: `runs/lora-r16/best`, chosen by **validation** loss
(40 val invoices), which turned out to be the last step (375, val loss 0.0038). `test` and `test_unseen` were not looked at
until training was over.

![loss curve](docs/loss_lora-r16.png)

### Accuracy: base vs fine-tuned (same invoices, same prompt, same image size, greedy decoding)

| Metric | base `test` | **LoRA `test`** | base `test_unseen` | **LoRA `test_unseen`** |
|---|---|---|---|---|
| **Whole-invoice accuracy** | 0.03 | **0.69** | 0.04 | **0.70** |
| Line-item F1 | 0.764 | **0.984** | 0.913 | **0.974** |
| Mean exact match, 13 header + total fields | 0.793 | **0.975** | 0.743 | **0.978** |
| Prediction passes all GST checks | 0.05 | **0.76** | 0.06 | **0.76** |
| JSON parse failures | 0.00 | 0.00 | 0.02 | 0.00 |
| seller_gstin exact match | 0.42 | 0.86 | 0.48 | 0.80 |
| buyer_gstin exact match | 0.57 | 0.92 | 0.54 | 0.98 |
| place_of_supply exact match | 0.47 | 0.99 | 0.58 | 1.00 |
| taxable_total / cgst / sgst / igst | 0.75 / 0.82 / 0.87 / 0.86 | 1.00 all | 0.62 / 0.58 / 0.68 / 0.68 | 0.98 / 1.00 / 1.00 / 1.00 |

n = 100 (`test`) and 50 (`test_unseen`), so each invoice is 1 and 2 points respectively. Per-field tables:
`python scripts/compare.py --split test base lora-r16`.

**The unseen layout did as well as the seen ones (0.70 vs 0.69).** What was learned (GST conventions, state codes,
which number is which) carries over to a layout never shown in training.

### What is still wrong (every failing invoice inspected: 31 on `test`, 15 on `test_unseen`)

Wrong fields across failing invoices: `test`: seller_gstin 14, buyer_gstin 8, buyer_name 6, items 5, invoice_number 3,
place_of_supply 1. `test_unseen`: seller_gstin 10, items 4, one each of invoice_date, buyer_gstin, taxable_total, buyer_name.

1. **GSTIN OCR is the main remaining error: 22 wrong GSTINs on `test`, 11 on `test_unseen`.** They are the same kinds
   of confusion as the base model's, just fewer: `O`↔`0`, `I`↔`J`↔`1`, `S`↔`5`, `B`↔`F`, swapped neighbouring
   letters (`ITT`→`TIT`), and one dropped or doubled character. Most are on `scan`/`photo` captures.
   **All 33 fail the mod-36 checksum, and none is a valid-but-different GSTIN.** The deterministic check therefore
   flags every one, which is exactly the case the M5 re-ask is for. Many are also position errors that a format rule
   would catch, such as a `0` in a letter position.
2. **Digit slips in line items (5 + 4 invoices).** Examples: `811`→`81`, `22269`→`22260`, `2983.19`→`2083.19`,
   HSN `090249`→`09249`, `998331`→`996331`, `1L`→`LL`. Once, the 12 % and 18 % rates were swapped between two items.
   The amount slips break `qty × rate ≈ taxable` or the tax-amount check, so M5 flags them. The HSN and description
   slips pass every check.
3. **`buyer_name` on cash sales (all 6 buyer-name errors on `test`, the 1 on `test_unseen`) comes from a labelling
   bug in my generator, not from the model.** B2C buyers are labelled `"Cash"`, `null`, or a person's name. When
   the label is `null`, the templates print a placeholder instead: "Cash" (`handwritten`), "Walk-in Customer"
   (`modern`) or "Cash Sale" (`billto`). So the same word on the page maps to two different answers, and the model
   can't know which one is expected. I did **not** change the scoring after seeing this, because that would be tuning
   on the test set. Fix for the next run: never print a placeholder that is also a label value. Four `test` invoices
   fail only on this field, so without the bug `test` whole-invoice accuracy would be 0.73 (stated for context only;
   the reported number stays 0.69).
4. **Other errors:**
   - Three invoice numbers misread: a dropped `/`, a dropped `1`, an extra `I`.
   - `test_00025` got place of supply `10` instead of `33`. It misread the seller GSTIN as starting with `10` and
     copied the seller's state.
   - One date with the wrong year (`2025`→`2023`), caught by no check.
   - One `taxable_total` with an extra digit (`76872.66`→`768872.66`). The totals check would flag it.

### Training cost (measured)

| | |
|---|---|
| Optimizer steps | 375 (1 epoch, 3 000 invoices) |
| Median time per step (8 invoices) | 26 s (≈ 3.3 s per invoice, forward + backward) |
| Sum of step times excluding one stall | **3.5 h** |
| Wall-clock recorded by the trainer | 11.5 h. Steps 283–289 took 0.8–1.4 h *each* (7.4 h total). The cause wasn't logged; the likely suspects are the Mac sleeping or heavy swapping (see below). |
| MPS memory during training | flat 5.2 GB |
| Resume | used once for real (killed after step 25, resumed) |
| Adapter size | 70 MB (`adapter_model.safetensors`) |

### Latency: **not comparable yet**, measured 2026-12-06

The eval logged 21.2 s/page (17 tok/s) for LoRA on `test` vs 9.2 s (54 tok/s) for the base model a day earlier.
That gap is **mostly the machine, not the model**. Re-running both side by side on the same 3 invoices on the same day:

| Same 3 invoices, back to back | tokens/s |
|---|---|
| base | 21.6 |
| LoRA adapter, un-merged (PEFT) | 15.4 |
| LoRA merged into the weights (`merge_and_unload`) | 23.5 |

So today the base model also runs at 22 tok/s instead of 54. During these runs the Mac had 16.6 of 17.4 GB swap in use,
an Ollama `llama-server` (7 GB) and the Docker VM (~1.2 GB resident) running alongside. The finding that holds:
**an un-merged PEFT adapter costs ~30 % decode speed; merging it removes that cost** (no extra matmuls). M4 therefore
merges before quantizing, and the base vs fine-tuned vs quantized latency table will be re-measured on an idle machine.
Accuracy numbers are unaffected: greedy decoding is deterministic regardless of speed.
