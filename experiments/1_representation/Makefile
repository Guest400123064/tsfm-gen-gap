ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

OUTPUTS = outputs/geometry.json outputs/capacity.json outputs/decoding.json outputs/intervention.json outputs/phase_advance_geometry.json
FIGS = figs/geometry.png figs/capacity.png figs/decoding.png figs/layers.png figs/intervention.png figs/phase_advance_geometry.png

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

outputs/intervention.json: scripts/intervene.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/residual.py
	$(PY) scripts/intervene.py --output $@

outputs/phase_advance_geometry.json figs/phase_advance_geometry.png &: scripts/phase_advance_geometry.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/phase_advance_geometry.py --output outputs/phase_advance_geometry.json --figure figs/phase_advance_geometry.png

$(filter-out figs/intervention.png figs/phase_advance_geometry.png,$(FIGS)) &: $(filter-out outputs/intervention.json outputs/phase_advance_geometry.json,$(OUTPUTS)) scripts/plot.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py --output-dir figs

figs/intervention.png: outputs/intervention.json scripts/plot_intervention.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot_intervention.py --output $@

clean:
	rm -rf outputs/* figs/*
