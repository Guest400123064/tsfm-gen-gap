ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

OUTPUTS = outputs/geometry.json outputs/capacity.json outputs/decoding.json
FIGS = figs/geometry.png figs/capacity.png figs/decoding.png figs/layers.png
INTERVENTION_BANDS = 4 5 5.3 6 7 8 8.9 10
INTERVENTION = outputs/intervention.json figs/intervention.png
CALIBRATION = outputs/calibration.json outputs/calibration_bound01.json
PHASE = outputs/phase_advance_geometry.json figs/phase_advance_geometry.png

.PHONY: all checkpoints clean intervention calibration

all: $(OUTPUTS) $(FIGS) $(INTERVENTION) $(PHASE)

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

intervention: $(INTERVENTION)

calibration: $(CALIBRATION)

$(PHASE) &: scripts/phase_advance_geometry.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/phase_advance_geometry.py --output outputs/phase_advance_geometry.json --figure figs/phase_advance_geometry.png

outputs/intervention.json: scripts/intervene.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/residual.py
	$(PY) scripts/intervene.py --bands $(INTERVENTION_BANDS) --output $@

figs/intervention.png: outputs/intervention.json scripts/plot_intervention.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot_intervention.py --input $< --output $@

outputs/calibration.json: scripts/calibrate.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/residual.py
	$(PY) scripts/calibrate.py --bound 0 --output $@

outputs/calibration_bound01.json: scripts/calibrate.py $(ROOT)/src/gap/backends.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/geometry.py $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/residual.py
	$(PY) scripts/calibrate.py --bound 0.1 --output $@

clean:
	rm -rf outputs/* figs/*
