[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![uv](https://img.shields.io/badge/package%20manager-uv-6E56CF.svg)](https://docs.astral.sh/uv/)
[![tests](https://img.shields.io/badge/tests-pytest-blue.svg)](tests/)
[![paper](https://img.shields.io/badge/paper-PDF-red.svg)](docs/paper/CameraReady2027.pdf)

# Time Series Foundation Models Struggle to Copy a Sine Wave

Code, experiments, and paper source for studying how time series foundation models fail on
simple periodic forecasts.

## Abstract

Time series foundation models (TSFMs) achieve strong aggregate benchmark scores, yet these
averages obscure how models fail on simple cases. We probe TSFMs on the minimal periodic
task: continuing a noiseless sinusoid. Surprisingly, failures concentrate where the task is
easiest. When a tone completes an integer number of cycles per patch, forecasting reduces
to copying the last patch; yet TimesFM 2.5 fails on 9 of 15 such copy bands and Timestral
fails exclusively on them, whereas Chronos-Bolt degrades across most of the tested
spectrum, worsening at higher frequencies. Spectral error decomposition shows that
residuals stay concentrated at the target frequency and follow distinct per-frequency
gain-phase profiles. At 6 of TimesFM's 11 failing bands, a single complex gain removes 79%
to 97% of held-out in-band error. Probing TimesFM's internals further reveals that target
phase remains linearly decodable from final hidden states at 10 of 11 failing bands and
the forecast head responds selectively to that phase geometry. Band-resolved diagnostics
thus expose failure structures that aggregate metrics conceal.

## Install

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Model checkpoints are downloaded
from the Hugging Face Hub on demand.

```bash
git clone https://github.com/Guest400123064/tsfm-gen-gap.git
cd tsfm-gen-gap
uv sync
```

## Run

```bash
uv run pytest -q
uv run ruff check .
```

The experiments are ordered by dependency:

```bash
make -C experiments/0_failure checkpoints
make -C experiments/0_failure
make -C experiments/1_residual
make -C experiments/2_representation
make -C experiments/3_appendix
```

Each group writes JSON/NPZ artifacts under `outputs/` and figures under `figs/`. Group 0
downloads the three model checkpoints; the later groups read earlier artifacts. Group 3 is
independent of the model runs.

To rebuild the camera-ready paper:

```bash
cd docs/paper
export TEXMFHOME="$PWD/../../.texmf" TEXMFVAR="$PWD/../../.texmf"
pdflatex CameraReady2027
bibtex CameraReady2027
pdflatex CameraReady2027
pdflatex CameraReady2027
```

## What is here

- `src/gap/` — shared data generation, model backends, probing, residual decomposition, and
  geometry utilities.
- `experiments/0_failure/` — three-model sweep over 60 bands and controlled phase advances.
- `experiments/1_residual/` — exact in-band/out-of-band decomposition and per-band complex
  gains.
- `experiments/2_representation/` — ring geometry, linear readouts, local interventions, and
  off-ring filtering for TimesFM 2.5.
- `experiments/3_appendix/` — spectral sanity checks, an aliasing null, and a sparse-band
  toy model.
- `docs/paper/` — AAAI workshop camera-ready (`CameraReady2027.tex`) and submission
  (`AnonymousSubmission2027.tex`) source, bibliography, figures, and compiled PDFs.
- `docs/references.md` — literature map and citation notes.
- `tests/` — unit tests plus checks for the numerical claims in the paper.

Models: `google/timesfm-2.5-200m-pytorch`, `amazon/chronos-bolt-base`, and
`mistralai/Timestral-209M`. All inputs are synthetic; no external forecasting dataset is
required.
