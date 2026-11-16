ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

STATES = outputs/states.npz outputs/states.json
GEOMETRY = outputs/geometry.json
READOUT = outputs/readout.json
INTERVENTION = outputs/intervention.json
FIGURE = figs/figure3.png outputs/figure3_summary.json
PHASE = outputs/phase_advance_geometry.json figs/phase_advance_geometry.png
FROZEN = $(ROOT)/experiments/0_failure/outputs/sweep.json $(ROOT)/experiments/1_residual/outputs/decomposition.json

.PHONY: all checkpoints clean

all: $(STATES) $(GEOMETRY) $(READOUT) $(INTERVENTION) $(FIGURE) $(PHASE)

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

$(FIGURE) &: scripts/plot_figure3.py $(GEOMETRY) $(READOUT) $(INTERVENTION)
	$(PY) scripts/plot_figure3.py

$(PHASE) &: scripts/phase_advance_geometry.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/phase_advance_geometry.py

clean:
	rm -rf outputs/* figs/*
