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

## M4: Merge + quantize (llama.cpp GGUF), measured 2026-12-06

Pipeline (`make quantize`, about 2 minutes once llama.cpp is built):
1. `scripts/merge.py`: fold the LoRA adapter into the bf16 weights (`merge_and_unload`, 21 s on the CPU).
2. `convert_hf_to_gguf.py`: language model → GGUF BF16; vision encoder + projector → a separate f16 `mmproj` file.
3. `llama-quantize`: BF16 → Q8_0 and Q4_K_M. Only the language model is quantized. **The vision encoder stays f16**:
   it is 0.82 GB, and it does the reading that the GSTIN errors come from.

llama.cpp is pinned to release `b13024`, built with Metal into `third_party/` (cmake from pip in `.venv`;
nothing is installed system-wide). Inference goes through `bahi/gguf_runtime.py`: a `llama-server` bound to 127.0.0.1,
with the same `fit_pixels` resize, the same 1 024-visual-token budget, the same prompt and greedy decoding as the PyTorch
path. Check: on the first two test invoices, the Q8_0 model produced *character-identical* output to the PyTorch LoRA model,
from the same 1 184 prompt tokens.

### Accuracy (same 100 `test` + 50 `test_unseen` invoices; `make eval-quant`)

| Metric | base | LoRA (PyTorch bf16) | LoRA GGUF BF16 | **Q8_0** | **Q4_K_M** |
|---|---|---|---|---|---|
| Whole-invoice accuracy, `test` | 0.03 | 0.69 | 0.68 | **0.67** | **0.64** |
| Whole-invoice accuracy, `test_unseen` | 0.04 | 0.70 | 0.70 | **0.68** | **0.66** |
| Line-item F1, `test` / `test_unseen` | 0.764 / 0.913 | 0.984 / 0.974 | 0.988 / 0.974 | 0.988 / 0.974 | 0.976 / 0.950 |
| Mean header/total exact match, `test` / `test_unseen` | 0.793 / 0.743 | 0.975 / 0.978 | 0.976 / 0.978 | 0.975 / 0.975 | 0.975 / 0.972 |
| Passes all GST checks, `test` / `test_unseen` | 0.05 / 0.06 | 0.76 / 0.76 | 0.76 / 0.74 | 0.75 / 0.70 | 0.72 / 0.72 |
| JSON parse failures | 0.00 / 0.02 | 0 | 0 | 0 | 0 |

**Paired view: how many invoices change relative to the PyTorch LoRA model**

| vs LoRA (PyTorch) | identical output text | right → wrong | wrong → right |
|---|---|---|---|
| GGUF BF16, `test` / `test_unseen` | 91 / 47 | 3 / 1 | 2 / 1 |
| Q8_0 | 89 / 45 | 4 / 2 | 2 / 1 |
| Q4_K_M | 70 / 40 | 11 / 3 | 6 / 1 |

How to read this: the **unquantized** BF16 GGUF already differs on 9 % of invoices, because llama.cpp's Metal kernels round
differently from PyTorch's and greedy decoding amplifies tiny differences. That is the runtime noise floor (±1–3 invoices).
**Q8_0 is within that noise. Q4_K_M costs a real but small ~4–5 points** of whole-invoice accuracy (net −5 on `test`,
−2 on `test_unseen`). Its extra errors are mostly single-character GSTIN misreads (7 of the 11 lost `test` invoices) plus
two line-item slips.

**Every wrong GSTIN from Q8_0 (36) and Q4_K_M (37) still fails the mod-36 checksum; none is valid-but-different.** So
quantization adds errors only of the kind the M5 check-and-re-ask is built to catch.

### Bug found: llama-server's prompt cache grew memory without bound
The first eval logged ~10 GB for llama-server against 1.9 GB in the smoke test. The cause is llama-server's default
8 GiB host-RAM prompt cache (`--cache-ram`): footprint grew 1.71 → 1.94 → 2.13 → 2.29 → 2.46 → 2.62 GB over 6 invoices.
Each invoice is a fresh prompt, so the cache is never reused here. With `--cache-ram 0` it stayed flat at 1.78 GB.
Fixed in `bahi/gguf_runtime.py` with a test. Accuracy is unaffected, and memory figures below are from after the fix.

### Speed, memory, size (`python scripts/latency.py --n 10`, all five back to back, 2026-12-06 16:41–16:47)

The same 10 `test` invoices for every variant, one untimed warm-up each. The machine was quieter than during the M3 eval:
memory free went from 39 % to 82 % during the run, and the base model ran at its original 54 tok/s. Raw:
`runs/latency/latency.json`.

| Variant | s / page | decode tok/s | memory (GB) | on disk (GB) | load (s) |
|---|---|---|---|---|---|
| base (PyTorch MPS, bf16) | 10.1 | 53.7 | 5.35 | 4.26 | 9.0 |
| LoRA merged (PyTorch MPS, bf16) | 7.3 | 54.2 | 5.40 | 4.26 | 3.9 |
| LoRA GGUF BF16 (llama.cpp Metal) | 6.4 | 62.3 | 5.65 | 4.27 | 6.1 |
| **LoRA GGUF Q8_0** | **4.6** | **86.8** | **3.81** | **2.65** | 1.0 |
| **LoRA GGUF Q4_K_M** | **3.6** | **109.2** | **3.04** | **1.93** | 1.0 |

- *Memory* is the macOS physical footprint of the process doing inference (Activity Monitor's "Memory"), the same
  measure for both runtimes. llama.cpp's figures are with weights fully loaded (`--load-mode none`). With its default
  memory-mapping, the footprint reads ~1.8 GB for every variant, because mapped file pages aren't counted, which would
  flatter it unfairly.
- *On disk* for GGUF = language model + the 0.82 GB f16 vision file.
- **Base vs merged LoRA, both PyTorch:** the same decode speed (54 tok/s), but LoRA is 28 % faster per page because it
  writes shorter answers: 397 vs 542 tokens on average, since it learned the compact output format.
- **Q4_K_M vs the fine-tuned PyTorch model: 2.0× faster per page, 56 % of the memory, 45 % of the disk,
  for −5 / −4 points of whole-invoice accuracy.** Q8_0: 1.6× faster, 71 % of the memory, −2 / −2 points.
- n = 10 for latency. One machine and one sitting, so treat differences under ~10 % as noise.

### Decision for the app (M6)
**Q8_0 is the default.** Its accuracy is within runtime noise of the full model, at 4.6 s/page and 3.8 GB. Q4_K_M is the
"low-memory" option for 8 GB Macs. The M5 check-and-re-ask matters more for Q4, since all of its extra errors are
checksum-detectable GSTIN misreads.

## M5: Check → one constrained re-ask → flag, measured 2026-12-06

`bahi/review.py`:
1. Run the GST checks on the model's first answer.
2. If any check fails, re-ask **once**, for only the fields the failed checks implicate (any `items[i]` → the whole item list).
   The re-ask shows the previous answer and the failed rules in plain words, plus a format hint for GSTINs and state codes.
   llama.cpp **constrains the output with a JSON schema** (grammar-based decoding): exactly those keys, GSTINs matching
   `^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$`, state code `^[0-9]{2}$`, date `YYYY-MM-DD`, HSN 4–8 digits.
3. Keep the re-asked values only if fewer checks fail. A changed value that no strong check can confirm (place of supply,
   date, names, invoice number) stays flagged anyway.
4. Everything still failing is flagged field by field with the reason. Values are never changed by code: every value
   shown is one the model read from the image.

Evaluation (`scripts/eval_review.py`): first answers are the cached greedy predictions from M4, and only invoices that
fail a check go back to the model. Besides accuracy, it measures what matters for trusting the output:
**silent errors** (wrong, but nothing flagged: the user would accept them unchecked), **false alarms** (right, but flagged),
and **accuracy of unflagged invoices** (what the user can accept without looking).

### Design choices were made on `val`, then frozen

| Choice (Q8_0, `val`, n = 100) | whole-invoice acc after | fixed / broken | silent errors | false alarms |
|---|---|---|---|---|
| no re-ask (checks + flags only) | 0.75 | – | 0.04 | 0.00 |
| re-ask showing the previous values | 0.75 | 0 / 0 | 0.05 | 0.00 |
| re-ask with the failed values masked as `"?"` | 0.79 | 4 / 0 | 0.06 | 0.00 |
| + keep weakly-checked changed values flagged (**chosen**) | **0.79** | **4 / 0** | **0.04** | **0.00** |

- **Showing the previous values fixed nothing**: in 21 re-asks the model mostly repeated its earlier answer.
  Masking them makes it actually re-read.
- So on `val` the re-ask's value is accuracy (+4 invoices fixed, none broken), not fewer silent errors: checks alone
  already leave only 4 % unflagged-wrong, and the chosen policy keeps it there.
- **Masking had a cost**: 2 of 6 accepted re-asks swapped a flagged wrong place of supply for an unflagged wrong one
  (`20` → `29`, true `08`). The tax-regime check knows intra- vs inter-state, not *which* state, so for an IGST invoice
  any other code passes. Hence rule 3.

### Results on `test` and `test_unseen` (policy frozen before these runs)

| | Q8_0 `test` | Q8_0 `test_unseen` | Q4_K_M `test` | Q4_K_M `test_unseen` |
|---|---|---|---|---|
| Whole-invoice accuracy, first answer | 0.67 | 0.68 | 0.64 | 0.66 |
| **Whole-invoice accuracy after re-ask** | **0.72** | **0.72** | **0.74** | **0.66** |
| Invoices fixed / broken by the re-ask | 5 / 0 | 2 / 0 | 10 / 0 | 0 / 0 |
| Invoices re-asked | 25 % | 30 % | 28 % | 28 % |
| Invoices flagged for review | 20 % | 22 % | 17 % | 26 % |
| **False alarms** (right but flagged) | **0** | **0** | **0** | **0** |
| **Silent errors** (wrong, no flag) | 8 % | 6 % | 9 % | 8 % |
| **Accuracy of unflagged invoices** | **0.90** | **0.92** | **0.89** | **0.89** |
| Share of wrong fields that are flagged | 0.70 | 0.69 | 0.64 | 0.71 |
| Added time per invoice (average over all) | 0.36 s | 0.55 s | 0.45 s | 0.50 s |

So with Q8_0 the app shows about 1 invoice in 5 with highlighted fields, never cries wolf, and about 9 in 10 of the rest
are entirely right. The re-ask costs ~2 s when it runs, and under 0.6 s per invoice on average.
Q4_K_M + re-ask (0.74) matches or beats Q8_0 + re-ask on `test` (0.72) but not on the unseen layout (0.66 vs 0.72).
With n = 100/50 that is within noise, so **Q8_0 stays the default**.

### What still gets through unflagged (Q8_0, all 11 silent errors on both splits inspected)

| Cause | Count | Why no check catches it |
|---|---|---|
| `buyer_name` "Cash" ↔ null | 5 | The generator labelling bug from M3: a placeholder word that is also a label value. Not a model error. |
| `invoice_number` misread (`VT/`→`VTI/`, dropped `1`, dropped `/`) | 3 | Free text; nothing to check it against. |
| HSN digit swap (`998719`→`996719`, `996331`→`998331`) | 2 | Both are valid SAC codes; checking the code against the item description is possible future work. |
| Rate `22269`→`22260` | 1 | 0.04 % off, inside the item-maths tolerance (0.5 %) that allows for printed rounded rates. |
| **Seller GSTIN replaced by the buyer's GSTIN on re-ask** | 1 | Valid checksum. **Fixed after this run** (see below). |

### A check added after the test run (reported separately; its effect is not measured on unseen data)
In `test_unseen_00025` the seller GSTIN failed its checksum by one character. With the old value masked, the re-ask
copied the **buyer's** GSTIN, which is valid, so the answer was accepted and became an unflagged error. On a tax invoice
the seller and buyer are different registrations, so `checks.py` now has a `gstins_distinct` rule. Re-running with it:
`val` is unchanged (so it would not have changed the design), and Q8_0 `test_unseen` goes from 6 % to 4 % silent errors
(0.92 → 0.95 unflagged accuracy). Nothing else changes. The table above shows the numbers from before this fix, since
the fix was found by looking at `test`.

### A wording change made while building the app (M6), re-measured 2026-12-07
The GSTIN check used to say *"checksum mismatch (last char should be 7)"*. In the app this invites the user to change
the last character until the checksum passes, but the misread is usually elsewhere (in `test_00000` it is the 6th
character, `L` for `T`). That "fix" would turn a caught error into a valid-looking wrong GSTIN. The same text also went
into the model's re-ask prompt. It now says *"fails the checksum, so at least one character is misread (look for O/0,
I/1, S/5, B/8)"*. Re-running everything with the current code: `test` and `test_unseen` are unchanged for both models
(Q8_0: 0.72 / 0.72 whole-invoice, 8 % / 4 % silent errors, 0 false alarms). On `val`, one fewer invoice is fixed:
0.78 instead of 0.79.

Raw: `runs/review/<model>-mask{,-before-distinct-check,-old-checksum-msg}/<split>/`.

## M6: Local web app, built 2026-12-07

`make app` → http://127.0.0.1:8000 (`MODEL=q4 make app` for the smaller model). FastAPI + one plain HTML/JS page, no CDN
and no external requests, so it works with Wi-Fi off.

**Flow:** drop JPG/PNG/PDF files (PDF: first page, with a warning if there are more; phone-photo EXIF rotation applied)
→ a background worker reads each one with the Q8_0 model through llama.cpp → GST checks → one constrained re-ask → flags.
The review screen shows the page next to an editable form. Flagged fields are highlighted, and each reason is shown once,
under the first field it involves. "Save and re-check" re-runs the checks on the user's values without calling the
model. "Mark reviewed" records that a person checked the invoice. "What the model first read" shows the raw first answer.

**Export** (Excel or CSV, UTF-8 with BOM so Excel shows ₹ and Indian names correctly):
- *Purchase register, GSTR-2B layout* (default): bills a shop **received**, to match against the 2B statement before
  claiming input tax credit.
- *Sales, GSTR-1 B2B layout*: bills it **issued**. Invoices without a buyer GSTIN go to a separate B2C sheet.
- One row per invoice per GST rate, as on the portal. Single-rate invoices use the printed taxes. Multi-rate invoices
  only print totals, so the split is computed (taxable × rate), adjusted by at most ₹1 so the rows add up exactly to
  the printed totals, and labelled "computed from rates".
- Extra columns: *Needs review* (flag reasons; the row is shaded red in Excel), *Reviewed*, *Source file*. A *Line
  items* sheet lists every item with its HSN/SAC.

**Privacy and safety:**
- Both the app and its llama.cpp server listen on 127.0.0.1 only.
- The `Host` header must be localhost, which blocks DNS rebinding.
- Every request that changes something needs an `X-Bahi: 1` header. Another website can't set it without a CORS
  pre-flight, which the app never approves, so a page you happen to have open can't upload, edit or delete.
- Responses are sent `no-store`.
- Page images live in `data/app/session-*/` (git-ignored) and are deleted on "Clear all", on a clean exit, and, if the
  app was killed, at its next start.
- A llama-server left behind by a killed app is stopped at the next start, but only if that pid is still a Bahi
  llama-server.

**Tested** (`tests/test_app.py`, a fake model, no GPU needed): upload → read → check → re-ask → flags; unreadable
answers; a crash on one page doesn't stop the queue; edits are re-checked without calling the model; PDF first page and
multi-page warning; EXIF rotation; unsupported files (text, HEIC, broken PDF) reported, not crashed; the header and Host
guards; delete / clear remove images from disk; per-rate export rows, portal date formats, B2B/B2C split, tax split
adding up to the paisa; CSV and Excel downloads.

**Checked by hand in the browser with the real Q8_0 model** (5 synthetic test invoices, one as a PDF): 3.5–5.2 s per
page, the same flags as in the M5 evaluation, the edit → re-check → all-pass flow, both exports opened with openpyxl.
Problems found and fixed during that check:
1. The misleading checksum message (above).
2. The same tax-regime reason was repeated under 4 fields.
3. The status text said the model "corrected" fields when only some of them had improved.
4. The line-item table was too narrow to show rates.
5. The page stopped polling for good after one failed request. It now shows "Can't reach Bahi" and reconnects.
6. Page images survived a killed app.

**Not done yet:**
- Drag-and-drop from Finder was not exercised by hand. Uploads went through the same `/api/docs` endpoint with curl,
  and the browser's file picker can't be driven by my tools.
- No real (non-synthetic) invoices have been through the app (M7).
- HEIC photos from iPhones are rejected with a clear message rather than converted.
- Cleanup was exercised for real only partly. Deleting leftover page images at the next start was checked: 1 image
  left by a stopped app was gone after restart. Stopping a llama-server orphaned by `kill -9` of the app is covered
  only by the unit test of the pid check; the full kill → restart sequence wasn't run.

## M7: Real-photo test set: tooling built 2026-12-07, **no real invoices measured yet**

There are **no real-photo numbers**. The tools to make and score a real set exist and are tested. No real bills have
been added, so every number in this file is still on synthetic invoices. [REPORT.md](REPORT.md) is the final write-up.

- `make redact`: local redaction page on http://127.0.0.1:8001 (same localhost safeguards as the app).
  - *Replace* boxes print a fake value over business names, GSTINs (checksum-valid, real state code kept) and invoice
    numbers, so those fields stay scorable.
  - *Black* boxes cover everything else. A blacked-out model field is excluded from scoring for that invoice
    (`ignore`; `Scorer.add(..., ignore=)`).
  - Saves only the redacted PNG, rebuilt from pixels so no EXIF survives. The original is never written.
- `make real-labels`: builds `data/real/real/labels.jsonl` from drafts marked done. It refuses any business name, GSTIN
  or invoice number that wasn't replaced or blacked out, and warns on labels that fail a GST check.
- `make eval-real`: Q8_0 first pass plus check → re-ask → flag, with the same metrics as M3–M5. Output goes to
  `runs/eval/gguf-Q8_0/real/` and `runs/review/gguf-Q8_0-mask/real/`. The review uses today's date for the
  "not in the future" check.
- `data/real/` is git-ignored. A test asserts that no module outside `bahi/tools/` mentions it, so training can't read it.

**Checked:**
- 16 tests in `tests/test_redact.py`: black boxes remove every original pixel; no EXIF in the saved PNG; fake GSTINs
  are valid and keep the state; the label guard refuses an unredacted name; only done, clean drafts are built; ignored
  fields are skipped in scoring; API header/Host guards. Full suite: 442 passed.
- Browser, with a generated test page: draw → replace name and GSTIN with fakes → black the phone → preview → save.
- Dry run of the scoring path on 5 *synthetic* stand-ins with the real Q8_0 model, to check the plumbing (one field
  ignored: n = 4 for that field, 5 for the others). The outputs were deleted. This is not a result.

**What I expect on real bills (a prediction, not a measurement):** lower accuracy than on synthetic. Handwriting,
thermal-paper fading, stamps, folds and unfamiliar layouts aren't in the generator.
