ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

.PHONY: all checkpoints clean

all: outputs/geometry.json outputs/readout.json

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch

outputs/geometry.json: scripts/geometry.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/geometry.py
	$(PY) scripts/geometry.py --output $@

outputs/readout.json: scripts/readout.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/geometry.py
	$(PY) scripts/readout.py --output $@

clean:
	rm -rf outputs/* figs/*
