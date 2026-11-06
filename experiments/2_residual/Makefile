ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

OUTPUTS = outputs/decomposition.json outputs/associations.json
FIGS = figs/natural_residuals.png figs/advance_residuals.png
FROZEN = $(ROOT)/experiments/0_failure/outputs/advance.json $(ROOT)/experiments/1_representation/outputs/capacity.json $(ROOT)/experiments/1_representation/outputs/decoding.json

.PHONY: all checkpoints clean

all: $(OUTPUTS) $(FIGS)

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch

$(OUTPUTS) &: scripts/run.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/residual.py $(FROZEN)
	$(PY) scripts/run.py --output-dir outputs

$(FIGS) &: scripts/plot.py outputs/decomposition.json $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py --input-dir outputs --output-dir figs

clean:
	rm -rf outputs/* figs/*
