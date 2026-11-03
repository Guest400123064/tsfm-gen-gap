ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

FIGS = figs/capacity.png figs/stats.png figs/predictor.png

.PHONY: all checkpoints clean

all: outputs/capacity.json outputs/stats.json outputs/predictor.json $(FIGS)

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch

outputs/capacity.json: scripts/capacity.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/capacity.py --output $@

outputs/stats.json: scripts/stats.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/stats.py --output $@

outputs/predictor.json: scripts/predictor.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/predictor.py --output $@

$(FIGS) &: outputs/capacity.json outputs/stats.json outputs/predictor.json scripts/plot.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
