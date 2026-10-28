ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

MODELS ?= timesfm,bolt,timestral
BANDS ?= 1-15
N_PHASE ?= 16
CTX_TIMESFM ?= 512
CTX_BOLT ?= 512
CTX_TIMESTRAL ?= 8192
HORIZON ?= 32
BATCH ?= 16

.PHONY: all checkpoints run clean

all: figs/retention_vs_band.png figs/forecast_examples.png figs/error_decomposition.png

# Populate the Hugging Face cache; the loaders read the same cache.
checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch
	$(HF) download amazon/chronos-bolt-base
	$(HF) download mistralai/Timestral-209M

outputs/census.json outputs/census.npz &: scripts/run.py scripts/models.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/run.py \
		--models $(MODELS) \
		--bands $(BANDS) \
		--n-phase $(N_PHASE) \
		--ctx-timesfm $(CTX_TIMESFM) \
		--ctx-bolt $(CTX_BOLT) \
		--ctx-timestral $(CTX_TIMESTRAL) \
		--horizon $(HORIZON) \
		--batch $(BATCH)

figs/retention_vs_band.png: outputs/census.json scripts/plot.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py --input $< --output $@

figs/forecast_examples.png figs/error_decomposition.png &: outputs/census.json outputs/census.npz scripts/diagnostics.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/diagnostics.py

run: outputs/census.json

clean:
	rm -rf outputs/* figs/*
