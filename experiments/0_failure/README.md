# Group 0 — dense pure-tone sweep

## TLDR

The three-model sweep covers 60 bands from 0.25 to 15.0, 20 phase advances, and 16
initial phases. It reports normalized MSE, not retention, so the behavioral results share
one scale with the residual decomposition.

## What it does

For patch `j` and within-patch time `τ`, the input is

```text
x_j(τ) = sqrt(2) cos(2πbτ/32 + φ0 + jΔ).
```

The context is 512 samples and the target is the next 32. Natural continuation uses
`Δ = 2πb (mod 2π)`; controlled advances vary `Δ` independently of `b`. The bands are
`0.25, 0.50, ..., 15.00`; the advance grid is `0, 0.1π, ..., 1.9π`. The phase grid has 16
uniformly spaced initial phases.

Each `(b, Δ)` cell averages NMSE over phases:

```text
NMSE = mean((prediction - target)^2) / mean(target^2).
```

The same cell also stores the copy-predictor NMSE, the mean complex phasor ratio, and
the exact decomposition into $E_{\mathrm{out}}$, $E_{\mathrm{gain}}$,
$E_{\mathrm{phase}}$, and $E_{\mathrm{aniso}}$.
Every model uses 512 context samples and a 32-step horizon, with batched inference.
Timestral's longer native context is not used.

`scripts/sweep.py` runs TimesFM 2.5, Chronos-Bolt, and Timestral; `scripts/reference.py`
computes the task-aware analytical reference. `scripts/plot.py` draws
the natural-continuation teaser, the TimesFM heatmap, and the cross-model appendix
heatmaps; white points mark natural continuation.

## Results

The results are a dense collection rather than a fixed table: `outputs/sweep.json`
contains the per-cell NMSE for every model. The heatmaps expose the interaction between
band and advance; aggregate tables are derived from the same file.

## How to run

```bash
make checkpoints
make
```

Artifacts are `outputs/sweep.json`, `outputs/reference.json`, and the three PNGs under
`figs/`.
