PY := .venv/bin/python

.PHONY: test data gallery baseline train eval-lora quantize eval-quant review app redact real-labels eval-real
test:            ## unit tests
	$(PY) -m pytest -q
data:            ## synthetic dataset -> data/synth (resumable)
	$(PY) -m bahi.synth.build --train 3000 --val 200 --test 300 --test-unseen 150
gallery:         ## sample images per template x capture -> docs/gallery
	$(PY) scripts/gallery.py
baseline:        ## un-fine-tuned model on held-out sets
	$(PY) scripts/evaluate.py --name base --split test --n 100
	$(PY) scripts/evaluate.py --name base --split test_unseen --n 50
train:           ## LoRA fine-tune on MPS (resumes from the latest checkpoint if interrupted)
	$(PY) -m bahi.train --name lora-r16 --epochs 1
	$(PY) scripts/plot_loss.py runs/lora-r16
eval-lora:       ## fine-tuned model on the same held-out sets as the baseline
	$(PY) scripts/evaluate.py --name lora-r16 --adapter runs/lora-r16/best --split test --n 100
	$(PY) scripts/evaluate.py --name lora-r16 --adapter runs/lora-r16/best --split test_unseen --n 50
	$(PY) scripts/compare.py --split test base lora-r16
	$(PY) scripts/compare.py --split test_unseen base lora-r16
quantize:        ## merge LoRA -> GGUF bf16 -> Q8_0 / Q4_K_M (builds llama.cpp into third_party/ if needed)
	bash scripts/quantize.sh
eval-quant:      ## quantized models through llama.cpp on the same held-out sets
	for q in BF16 Q8_0 Q4_K_M; do \
	  $(PY) scripts/evaluate.py --name gguf-$$q --gguf models/gguf/bahi-lora-r16-$$q.gguf --split test --n 100 && \
	  $(PY) scripts/evaluate.py --name gguf-$$q --gguf models/gguf/bahi-lora-r16-$$q.gguf --split test_unseen --n 50; \
	done
review:          ## check -> one constrained re-ask -> flag, on the quantized models' cached first answers
	for q in Q8_0 Q4_K_M; do \
	  $(PY) scripts/eval_review.py --name gguf-$$q --gguf models/gguf/bahi-lora-r16-$$q.gguf --split test --n 100 --variant mask && \
	  $(PY) scripts/eval_review.py --name gguf-$$q --gguf models/gguf/bahi-lora-r16-$$q.gguf --split test_unseen --n 50 --variant mask; \
	done
app:             ## the offline web app on http://127.0.0.1:8000 (MODEL=q4 for the smaller model)
	$(PY) -m bahi.app.server --model $(or $(MODEL),q8)
redact:          ## redaction tool for real invoice photos on http://127.0.0.1:8001 -> data/real/real/
	$(PY) -m bahi.tools.redact
real-labels:     ## check hand-completed drafts, build data/real/real/labels.jsonl
	$(PY) scripts/real_set.py
eval-real:       ## Q8_0 (first pass, then check -> re-ask -> flag) on the real-photo test set
	$(PY) scripts/real_set.py
	$(PY) scripts/evaluate.py --name gguf-Q8_0 --gguf models/gguf/bahi-lora-r16-Q8_0.gguf --data data/real --split real
	$(PY) scripts/eval_review.py --name gguf-Q8_0 --gguf models/gguf/bahi-lora-r16-Q8_0.gguf --data data/real --split real --variant mask --today $$(date +%F)
