ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

OUTPUTS = outputs/geometry.json outputs/capacity.json outputs/decoding.json
FIGS = figs/geometry.png figs/capacity.png figs/decoding.png

.PHONY: all checkpoints clean

all: $(OUTPUTS) $(FIGS)

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch

outputs/geometry.json: scripts/geometry.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py
	$(PY) scripts/geometry.py --output $@

outputs/capacity.json: scripts/capacity.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/capacity.py --output $@

outputs/decoding.json: scripts/decoding.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/decoding.py --output $@

$(FIGS) &: $(OUTPUTS) scripts/plot.py $(ROOT)/src/gap/plotting.py $(ROOT)/experiments/0_failure/outputs/advance.json
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
