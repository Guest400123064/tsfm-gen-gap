ROOT ?= ../..
PY ?= $(ROOT)/.venv/bin/python
SEEDS ?= 0,1,2
STEPS ?= 2000

FIGS = figs/spectral.png figs/toy.png figs/aliasing.png

.PHONY: all clean

all: outputs/spectral.json outputs/toy.json outputs/aliasing.json $(FIGS)

outputs/spectral.json: scripts/spectral.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/probe.py
	$(PY) scripts/spectral.py --output $@

outputs/toy.json: scripts/toy.py $(ROOT)/src/gap/data.py $(ROOT)/src/gap/model.py $(ROOT)/src/gap/probe.py $(ROOT)/src/gap/geometry.py
	$(PY) scripts/toy.py --seeds $(SEEDS) --steps $(STEPS) --output $@

outputs/aliasing.json: scripts/aliasing.py $(ROOT)/src/gap/data.py
	$(PY) scripts/aliasing.py --output $@

$(FIGS) &: outputs/spectral.json outputs/toy.json outputs/aliasing.json scripts/plot.py $(ROOT)/src/gap/plotting.py
	$(PY) scripts/plot.py --output-dir figs

clean:
	rm -rf outputs/* figs/*
