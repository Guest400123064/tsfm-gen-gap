ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
HF ?= $(ROOT)/.venv/bin/hf

LO ?= 0.1
HI ?= 15
STEP ?= 0.05
N_PHASE ?= 32
BATCH ?= 64

FIGS = $(addprefix figs/,ring_atlas.png frequency_trajectories.png \
	frequency_continuity.png power_scaling.png)

.PHONY: all checkpoints run clean

all: $(FIGS)

checkpoints:
	$(HF) download google/timesfm-2.5-200m-pytorch

outputs/geometry.json outputs/geometry.npz &: scripts/run.py
	$(PY) scripts/run.py \
		--lo $(LO) --hi $(HI) --step $(STEP) \
		--n-phase $(N_PHASE) --batch $(BATCH)

figs/ring_atlas.png figs/frequency_trajectories.png figs/frequency_continuity.png &: outputs/geometry.json outputs/geometry.npz scripts/plot.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py

outputs/power.json outputs/power.npz &: scripts/power.py scripts/run.py
	$(PY) scripts/power.py --n-phase $(N_PHASE) --batch $(BATCH)

figs/power_scaling.png: outputs/power.json outputs/power.npz scripts/plot_power.py
	$(PY) scripts/plot_power.py

run: outputs/geometry.json outputs/power.json

clean:
	rm -rf outputs/* figs/*
