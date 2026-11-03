ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

FIGS = figs/census.png figs/advance_heatmap.png figs/advance_curves.png

.PHONY: all checkpoints clean

all: outputs/census.json outputs/advance.json $(FIGS)

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch
	$(HF) download amazon/chronos-bolt-base
	$(HF) download mistralai/Timestral-209M

outputs/census.json: scripts/census.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/census.py --output $@

outputs/advance.json: scripts/advance.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/advance.py --output $@

$(FIGS) &: outputs/census.json outputs/advance.json scripts/plot.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
