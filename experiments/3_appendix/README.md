# Group 3 — appendix controls

## TLDR

A rectangular-window leakage proxy does not predict the observed failure set. A minimal
raw-waveform transformer learns rotations at its two training bands but fails to transfer
to held-out bands; this reproduces sparse-support failure, not TimesFM's cause.

## What it does

All stimuli use the shared equation, 32-sample patches, and unit power.

- `spectral.py`: exact per-patch phasor advance and patch spectra at b4/b5/b5.3/b6/b8.
  It checks the distinction between integer-band copy and fractional-band leakage.
- `aliasing.py`: a rectangular-window out-of-bin-energy null at the seven displayed
  bands. It tests only that simple proxy, not every tokenizer aliasing mechanism.
- `toy.py`: two-layer SimTFM (width 64, four heads, nonlinear GLU encoder and SiLU
  residual head), context/horizon 512/32. Three seeds each train for 2000 steps, batch 64,
  Adam `lr=1e-3`. Every training sequence samples band from `{4,8}`, phase uniformly on
  `[0,2π)`, and per-patch advance uniformly on `[0,2π)`. Broad advances prevent the
  integer-natural training task from being solved by copy.

Toy evaluation uses the same 19 bands, 20 advances, and 16 phases as the main analyses.
Natural target decoding uses leave-one-phase-out; controlled target decoding uses
leave-one-advance-out. Both include training-mean and fixed-seed shuffle controls. Natural
integer-band decoding can still be copy, so transfer claims come from controlled advances.
Metrics are retention, phasor error, last-state ring fit, and target-phasor `R²`.

## Results

The aliasing proxy flags working b5.3/b10.3 and gives zero leakage at failing integer
bands; it does not explain the observed set.

Across three toy seeds, mean natural retention is 1.008 at b4 and 1.000 at b8, while no
held-out band exceeds 0.292. Controlled target `R²` is 0.999 at both training bands;
held-out examples span -0.202..0.249 at b5 and -0.147..0.533 at b5.3. Many failing states
retain ring structure, but b4.5/b6.5 show that the toy does not reproduce TimesFM's exact
geometry profile. The toy establishes a minimal sparse-support failure, not a mechanism
for the pretrained model.

![Spectral](figs/spectral.png)

![Toy](figs/toy.png)

*Mean and population standard deviation over three training seeds.*

![Aliasing](figs/aliasing.png)

## How to run

```bash
make
make clean
```

Artifacts are `outputs/{spectral,toy,aliasing}.json` and matching PNGs. Toy options are
`--seeds 0,1,2`, `--steps 2000`, and `--batch 64`.
