# Group 1 — anatomy

## TLDR

The tokenizer is a clean 2-D phasor analyzer; the last layer keeps a phase code but
distorts some rings and misaligns the last-layer plane with the head's rank-2 readout.
Geometry alone is not enough to forecast.

## Experiments

- `scripts/geometry.py` — tokenizer vs last-layer harmonic ring geometry across bands.
- `scripts/readout.py` — head row space, principal angles to the last-layer ring,
  ring energy in the readout subspace, and many-to-one structure.

## Results

`geometry.json` (150 bands, 0.1 spacing): tokenizer harmonic `R²` median 0.996, min
0.972; last-layer median 0.958, min -1.033. The last-layer ring is clean at some bands
and badly distorted at others; adjacent last-layer planes are not stable (median maximum
principal angle ≈0.99 rad).

`readout.json` (principal cosines `c1/c2`, ring energy in `R_b`):

| band | cosine | ring energy |
|---|---:|---:|
| 4 | 0.748 / 0.699 | 0.523 |
| 5 | 0.222 / 0.164 | 0.035 |
| 6 | 0.070 / 0.015 | 0.002 |
| 7 | 0.315 / 0.295 | 0.083 |
| 8 | 0.746 / 0.636 | 0.469 |
| 15 | 0.080 / 0.000 | 0.002 |

This is the anatomy claim: the tokenizer is a clean 2-D analyzer, but the last layer
does not preserve a clean ring, and the head's rank-2 row space is often far from the
last-layer plane. Geometry is not sufficient for a forecast.

## How to run

```bash
make checkpoints
make
make clean
```
