ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

MODELS ?= timesfm,bolt,timestral
BANDS ?= 1,2,3,4,4.5,5,5.3,6,6.5,7,8,9,10,10.3,11,12,13,14,15
N_PHASE ?= 16
CTX_TIMESFM ?= 512
CTX_BOLT ?= 512
CTX_TIMESTRAL ?= 8192
HORIZON ?= 32
BATCH ?= 16

GALLERIES = figs/appendix_timesfm.png figs/appendix_bolt.png figs/appendix_timestral.png

.PHONY: all checkpoints run clean

all: figs/retention_vs_band.png figs/forecast_examples.png $(GALLERIES)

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

figs/forecast_examples.png: outputs/census.json outputs/census.npz scripts/diagnostics.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/diagnostics.py

$(GALLERIES) &: outputs/census.json outputs/census.npz scripts/gallery.py scripts/diagnostics.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/gallery.py

run: outputs/census.json

clean:
	rm -rf outputs/* figs/*
