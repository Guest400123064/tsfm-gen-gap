# Group 3 — appendix controls

## TLDR

Controls that support the main text but do not carry the claim: the spectral sanity
check, the DFT diagonal-basis consistency check, the raw-waveform toy, and the
patch-aliasing proxy. The two-patch minimal-map experiment (old E9) is archived and out
of scope.

## Experiments

- `scripts/spectral.py` — integer vs fractional tone spectra under the 32-sample patch.
- `scripts/dft.py` — DFT-feature transformer with fixed mixing and a learned readout;
  checks whether the task is easy in a diagonal basis.
- `scripts/toy.py` — SimTFM sparse-diet toy; nonlinear patch encoder and head.
- `scripts/aliasing.py` — simple patch-aliasing prediction vs the observed band set.

## Results

`spectral.json`: integer bands have zero coefficient advance and a single DFT bin;
`b=5.3` has advance `1.885 = 2π·0.3` and leakage into neighboring bins. `aliasing.json`
is a null control: a rectangular-window leakage predictor flags the fractional bands
`5.3/10.3` as the failures, but those are the bands that work; the integer bands have
zero leakage. A rectangular-window leakage proxy does not predict the observed failure
set; this does not rule out other aliasing mechanisms in the tokenizer or phase jumps.

`dft.json`: all four coupling levels reach `r≈0.999`, `Δk≈0.001`, ring `R²≈0.999`.
The DFT-feature transformer solves the task; this shows the task is easy in a diagonal
basis, not that TimesFM's transport is exonerated. `toy.json`: SimTFM (nonlinear GLU
encoder + SiLU residual head) trained on {4,8} gives `r≈1` at b4/b8 and
`r≈0.001–0.009` at b5/6/7; last-layer ring `R²` stays 0.73–0.98. The toy also fails at
held-out bands while its state admits a 2-D harmonic fit; we did not probe its readout.

## Figures

![Spectral](figs/spectral.png)

*Figure 3.1 — Left: measured per-patch coefficient advance vs `2π·frac(b)`. Integer
bands have zero advance; b=5.3 has `1.885` rad. Right: mean patch spectrum for b4
(single bin) and b5.3 (leakage into neighboring bins).*

![DFT](figs/dft.png)

*Figure 3.2 — DFT-feature control: mean retention and ring `R²` across cross-bin
coupling α. The task is easy in the diagonal DFT basis at every α; this is a consistency
check, not a claim that TimesFM's transport is exonerated.*

![Toy](figs/toy.png)

*Figure 3.3 — SimTFM trained on bands {4,8} with a nonlinear GLU encoder and SiLU head.
Held-out b5/6/7 fail despite a last-layer state that admits a 2-D harmonic fit; the toy
has no readout probe, so this supports “ring present + failure,” not the full mechanism.*

![Aliasing](figs/aliasing.png)

*Figure 3.4 — Rectangular-window leakage proxy. It flags the fractional bands 5.3/10.3,
which actually work, and gives zero for the failing integer bands; this proxy does not
predict the observed failure set and does not rule out other aliasing mechanisms.*

## How to run

```bash
make
make clean
```
