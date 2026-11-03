# Group 2 — probing

## TLDR

Phase is linearly accessible from the last-block state; `Δ` is above a constant-mean
baseline only at b4/b8; the target coefficient is not recovered at b5/b5.3 by this
linear probe. Decodability is not use: a clean 2-D ring readout can be near-perfect
while the model's forecast is wrong. The section separates linear decodability from
readout/map failure; it does not claim the model represents or uses the statistics.

## Experiments

- `scripts/capacity.py` — landmark 2-D ring probe vs fold-safe PCA2/PCA4, p0/P20.
- `scripts/stats.py` — phase, `Δ`, and target-coefficient probes; leave-one-`Δ`-out.
- `scripts/predictor.py` — decode sufficient statistics and synthesize the next 32
  samples; compare with the model and an end-to-end ridge. **Appendix negative result**,
  not main evidence.

## Results

`capacity.json` (P20, revin path; `L` = landmark2d, `P2/P4` = fold-safe PCA).
The `p0` control is `L=1.000` and `P2=1.000` at every band; the last layer is where the
capacity contrast appears.

| band | model `r` | L | P2 | P4 |
|---|---:|---:|---:|---:|
| 4 | 1.015 | 1.000 | 1.000 | 1.000 |
| 5 | 0.139 | 0.947 | 0.962 | 0.999 |
| 7 | 0.121 | 0.932 | 0.702 | 0.969 |
| 10 | 0.006 | 0.896 | 0.699 | 0.997 |
| 6 | 0.004 | 0.672 | 0.721 | 0.981 |
| 15 | 0.007 | 0.392 | 0.393 | 0.942 |
| 14 | 0.033 | 0.638 | 0.909 | 0.986 |

`b=14` is intermediate (`PCA2=0.909`); `b=13` is ambiguous under the three-landmark
plane (`L=0.819`, `PCA2=0.960`). Do not call them a clean binary split.

`stats.json`: phase `R²≈0.999` at all four bands; `Δ` cosine 0.745 (b4), 0.624 (b5),
0.802 (b8), 0.420 (b5.3); target `R²` 0.619 (b4), -0.106 (b5), 0.643 (b8), -0.221
(b5.3). `predictor.json` is still a first run: `r=1` by construction, so only `Δk`
matters; it is not yet a positive result.

## Figures

![Capacity](figs/capacity.png)

*Figure 2.1 — Left: held-out `R²` for the p0 landmark, P20 landmark, P20 PCA2, and
P20 PCA4 across bands. Right: probe `R²` vs the model's own retention, with selected
bands annotated. b5 is 2-D but misaligned; b7/b10 have PCA2 below the landmark plane;
b6/b11/b15 need a 4-D code; b14 is intermediate.*

![Stats](figs/stats.png)

*Figure 2.2 — Phase, advance `Δ`, and target-coefficient probes at b4/5/8/5.3. Phase is
near-perfect; `Δ` is above the constant-mean baseline (dashed `.387`) only at b4/b8;
target `R²` is negative at b5/b5.3 for this linear probe.*

![Predictor](figs/predictor.png)

*Figure 2.3 — Appendix negative result: `Δk` for the probe predictor, a direct ridge,
and the model. The probe uses true band and amplitude, so `r=1` by construction; it is
worse than the model at b4/b5/b5.3 and better only at b8.*

## How to run

```bash
make checkpoints
make
make clean
```
