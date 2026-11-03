ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

FIGS = figs/geometry.png figs/readout.png

.PHONY: all checkpoints clean

all: outputs/geometry.json outputs/readout.json $(FIGS)

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch

outputs/geometry.json: scripts/geometry.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/geometry.py
	$(PY) scripts/geometry.py --output $@

outputs/readout.json: scripts/readout.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/geometry.py
	$(PY) scripts/readout.py --output $@

$(FIGS) &: outputs/geometry.json outputs/readout.json scripts/plot.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
