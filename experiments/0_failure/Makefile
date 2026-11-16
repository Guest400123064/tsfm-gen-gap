ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

.PHONY: all checkpoints clean

FIGS = figs/teaser.png figs/heatmap.png figs/appendix_heatmaps.png

all: outputs/sweep.json outputs/forecasts.npz outputs/reference.json $(FIGS)

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch
	$(HF) download amazon/chronos-bolt-base
	$(HF) download mistralai/Timestral-209M

outputs/sweep.json outputs/forecasts.npz &: scripts/sweep.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/sweep.py --output outputs/sweep.json

outputs/reference.json: scripts/reference.py scripts/sweep.py $(ROOT)/src/gap/data.py
	$(PY) scripts/reference.py

$(FIGS) &: outputs/sweep.json scripts/plot.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
