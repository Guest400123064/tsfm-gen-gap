# Group 1 — full-waveform decomposition

## TLDR

This group decomposes the stored 60-band behavior forecasts into out-of-band, gain,
phase, and anisotropic components, and tests one complex per-band calibration factor
$\kappa$. It reruns no model; it reads the forecasts produced by `0_failure`.

## What it does

`scripts/run.py` loads `../0_failure/outputs/forecasts.npz`, which contains the target
window and the median forecasts of TimesFM 2.5, Chronos-Bolt, and Timestral for all
60 bands × 20 advances × 16 phases. For each `(b, Δ, phase)` it computes

```text
E_total = E_out + E_gain + E_phase + E_aniso
```

and averages each term over the 16 phases. `E_aniso` is signed; it captures the
non-orthogonality of the 32-sample harmonic basis at fractional bands. It is not an
energy.

The output schema is `models.<name>.cells`, with one cell per `(b, Δ)`. Every cell
contains the four component means, `E_total`, and the natural/copy flags.

`scripts/kappa.py` fits one complex factor on the even phases of each failing natural
band, applies it to the odd phases, and classifies the result as calibration, partial, or
collapse. It uses true band and phase labels and is diagnostic, not a repair.

## How to run

```bash
make
```

Artifacts: `outputs/decomposition.json`, `outputs/kappa.json`,
`outputs/superposition.json`, and `figs/kappa.png`.

![κ curves](figs/kappa.png)

## Results

Six of the eleven failing natural bands are calibration errors: one complex κ fitted on
even phases removes 79–97% of held-out in-band error (median 90%). b11 is partial; b6,
b13.5, b14, and b15 collapse. No shared κ exists across bands. The diagnostic uses true
band and phase labels and is not a repair.

The old natural/advance residual plots, associations, capacity/decoding joins, and
`plot.py` were removed when the behavior grid changed. Geometry, probing, and
intervention are rewritten separately in `2_representation`.
