# Group 1 — full-waveform decomposition

## TLDR

This group decomposes the stored 60-band behavior forecasts into out-of-band, gain,
phase, and anisotropic components. It reruns no model; it reads the forecasts produced by
`0_failure` and applies the exact harmonic projection from Appendix C of the draft.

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
contains the four component means, `E_total`, the natural/copy flags, and the design
grid.

## How to run

```bash
make
```

Artifacts: `outputs/decomposition.json`.

The old natural/advance residual plots, associations, capacity/decoding joins, and
`plot.py` were removed when the behavior grid changed. Geometry, probing, and
intervention are rewritten separately in `2_representation`.
