PY := .venv/bin/python

.PHONY: test data gallery baseline train eval-lora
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
