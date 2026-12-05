PY := .venv/bin/python

.PHONY: test data gallery baseline
test:            ## unit tests
	$(PY) -m pytest -q
data:            ## synthetic dataset -> data/synth (resumable)
	$(PY) -m bahi.synth.build --train 3000 --val 200 --test 300 --test-unseen 150
gallery:         ## sample images per template x capture -> docs/gallery
	$(PY) scripts/gallery.py
baseline:        ## un-fine-tuned model on held-out sets
	$(PY) scripts/evaluate.py --name base --split test --n 100
	$(PY) scripts/evaluate.py --name base --split test_unseen --n 50
