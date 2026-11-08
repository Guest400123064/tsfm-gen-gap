# Group 2 — full-waveform residuals

## TLDR

Natural failures have different residual signatures. Most are gain-dominated
(b6/b7/b10/b11/b14/b15), while b5/b6.5/b13 are phase-dominated and b9 is nearly tied.
High `p20` target decodability coexists with large waveform error. These decompositions
describe the error; they do not show a repair or a causal site.

## What it does

Pass A evaluates 19 natural bands × 32 phases and joins frozen `p20` geometry and
capacity. Its first 16 phases match Section 1's full-circle grid; the other 16 are
interleaved midpoints. Pass B evaluates nine bands × 20 advances × 16 phases and joins
frozen decoding scores. Every window uses least-squares projection and target-energy
normalization before aggregation. The copy predictor is the last input patch, passed
through the same projector; phase aggregates are circular.

The decomposition is:

```text
E_total = E_in + E_out
E_in    = E_gain + E_phase + E_aniso
```

`E_aniso` is a signed in-band residual after gain and phase; it is not an energy. No
hidden states or probes are recomputed.

## Results

| band | total | gain | phase | anisotropy residual | out of band |
|---|---:|---:|---:|---:|---:|
| 4 | 0.000402 | 0.000106 | 0.000133 | ~0 | 0.000163 |
| 5 | 2.070244 | 0.407363 | 1.308518 | ~0 | 0.354364 |
| 5.3 | 0.001568 | 0.000135 | 0.000369 | 0.000016 | 0.001049 |
| 7 | 0.673075 | 0.430686 | 0.137726 | ~0 | 0.104664 |
| 8 | 0.000070 | 0.000014 | 0.000018 | ~0 | 0.000038 |
| 10.3 | 0.019214 | 0.001233 | 0.010227 | 0.000038 | 0.007715 |

`p20` PCA4 target `R²` is 0.999 at b5 and 0.969 at b7 despite these errors. Across
advances, b8 phase energy rises from 0.00002 naturally to 2.57142 at `Δ=0.9π`. Model
total is below copy in 146/180 cells. Copy has `g=1`, zero out-of-band energy, and
maximum fractional anisotropy magnitude 0.00119.

Pass B matches Section 1 within `8.73e-8`; Pass A first-16 subsets match within `3.77e-8`.
Spearman joins are descriptive (`n=19` or `9`); exact values are in `associations.json`.

## Figures

![Natural residuals](figs/natural_residuals.png)

*Absolute normalized components for canonical and all 19 bands. Anisotropy is a signed
residual, not an energy; numbers annotate small fractional-band values. Lower panels are
descriptive joins, not causal evidence.*

![Advance residuals](figs/advance_residuals.png)

*Stars mark natural continuation. The two copy curves nearly overlap; small
fractional-band anisotropy separates them. The lower panel is appendix material.*

## How to run

```bash
make checkpoints
make
make clean
```

Defaults: context 512, horizon 32, batch 16, seed 0. Outputs are
`outputs/{decomposition,associations}.json` and the two PNGs above.
