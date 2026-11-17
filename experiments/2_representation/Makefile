ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

STATES = outputs/states.npz outputs/states.json
GEOMETRY = outputs/geometry.json
READOUT = outputs/readout.json
INTERVENTION = outputs/intervention.json
FIGURE = figs/figure3.png figs/ring_examples.png outputs/figure3_summary.json
REPROJECTION = outputs/reprojection.json figs/reprojection.png
FROZEN = $(ROOT)/experiments/0_failure/outputs/sweep.json $(ROOT)/experiments/1_residual/outputs/decomposition.json

.PHONY: all checkpoints clean

all: $(STATES) $(GEOMETRY) $(READOUT) $(INTERVENTION) $(FIGURE) $(REPROJECTION)

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch

$(STATES) &: scripts/natural_states.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py
	$(PY) scripts/natural_states.py

$(GEOMETRY): scripts/ring_geometry.py $(STATES) $(FROZEN)
	$(PY) scripts/ring_geometry.py --output $@

$(READOUT): scripts/readout.py $(STATES) $(GEOMETRY)
	$(PY) scripts/readout.py --output $@

$(INTERVENTION): scripts/intervene.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/residual.py
	$(PY) scripts/intervene.py --output $@

$(FIGURE) &: scripts/plot_figure3.py $(STATES) $(GEOMETRY) $(READOUT) $(INTERVENTION) $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot_figure3.py

$(REPROJECTION) &: scripts/reproject.py scripts/plot_figure3.py $(STATES) $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/reproject.py

clean:
	rm -rf outputs/* figs/*
