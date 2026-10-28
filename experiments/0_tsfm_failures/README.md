# Experiment 0 — pure-tone failure census

## TLDR

Reproduce the band-selective pure-tone failure on TimesFM 2.5, Chronos-Bolt, and
Timestral. All three models lose most of the tone energy at some integer bands while
off-grid neighbors remain predictable; the failure set follows each model's own patch
lattice / training recipe rather than a universal frequency law.

## What it does

- Probes integer bands `b = 1..15`, 16 evenly spaced phases each.
- Tone: `x(t) = sqrt(2) cos(2π b t / 32 + φ)`, unit power.
- Context 512 for TimesFM and Bolt; 8192 for Timestral (its pretraining context; at 512
  its failure is much weaker). Horizon 32.
- Scores the median forecast with `r` (energy retention), `khat` (complex amplitude ratio),
  and `delta_k = |khat - 1|` (phase-aware error).
- Models: `google/timesfm-2.5-200m-pytorch` (patch 32),
  `amazon/chronos-bolt-base` (patch 16), `mistralai/Timestral-209M` (patch 32).

TimesFM and Bolt use a short context to match the earlier probe batteries; Timestral needs
its native long context to expose the failure. This is a model-specific protocol, not a
claim that context length is irrelevant.

## Results

Run `make` to regenerate. The main output is the retention curve:

![pure-tone retention](figs/retention_vs_band.png)

Key numbers are written to `outputs/census.json`; the short version:

- **TimesFM 2.5 (ctx 512)**: b4 1.015, b8 0.996; b5 0.135, b6 0.007, b10 0.007,
  b15 0.007.
- **Chronos-Bolt (ctx 512)**: b2 0.997, b8 0.973; b3 0.082, b5 0.075, b7 0.005,
  b9–b11 and b13–b15 ≈ 0.
- **Timestral-209M (ctx 8192)**: b8 1.002, b4 0.959; b15 0.056, b10 0.223, b7 0.226,
  b13 0.255, b11 0.322, b14 0.458, b5 0.560.

The TimesFM and Bolt numbers reproduce the earlier census; the Timestral 8192 result matches
the earlier 209M run. The failure is model-specific and graded, not one universal law.

## How to run

From this directory:

```bash
make checkpoints   # hf download the three model repos into the HF cache
make               # run the census and build figs/retention_vs_band.png
```

Useful overrides:

```bash
make MODELS=timesfm BANDS=4-6 N_PHASE=4 BATCH=4
make CTX_TIMESTRAL=512            # shorter Timestral context
make clean
```

Artifacts: `outputs/census.json`, `outputs/census.npz`, `figs/retention_vs_band.png`.
`make` assumes the repo virtualenv at `../../.venv`; run `uv sync` first if it is missing.
