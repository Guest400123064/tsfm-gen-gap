ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

FORECASTS = $(ROOT)/experiments/0_failure/outputs/forecasts.npz

.PHONY: all checkpoints clean

all: outputs/decomposition.json outputs/kappa.json outputs/superposition.json figs/kappa.png

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch
	$(HF) download amazon/chronos-bolt-base
	$(HF) download mistralai/Timestral-209M

outputs/decomposition.json: scripts/run.py $(FORECASTS) $(ROOT)/experiments/0_failure/outputs/sweep.json $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/data.py
	$(PY) scripts/run.py --output $@

outputs/kappa.json: scripts/kappa.py $(FORECASTS) $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/data.py
	$(PY) scripts/kappa.py --output $@

outputs/superposition.json: scripts/superposition.py outputs/kappa.json $(FORECASTS) $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/superposition.py --output $@

figs/kappa.png: scripts/plot_kappa.py outputs/kappa.json $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot_kappa.py

clean:
	rm -rf outputs/* figs/*
