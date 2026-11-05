# Group 1 — representation

## TLDR

Last-patch phase and the true next-window phasor are linearly decodable from P20 at all
nine tested bands. The old b5/b5.3 target-null result did not replicate under this dense
grid with grouped CV and is not directly comparable to the old sparse six-`Δ` result.
These are held-out decodability results, not evidence that the model uses the information.

## What it does

- `geometry.py`: 150 bands, 32 phases, harmonic ring fits on held-out phases.
- `capacity.py`: p0/P20 landmark and fold-safe PCA2/PCA4 capacity contrast.
- `decoding.py`: nine bands × 20 advances × 16 phases on the deployed revin path.
  Linear and train-fold-PCA-16 quadratic probes decode last-input-patch phase,
  advance `Δ`, and the true next-window phasor. Frequency uses shared held-out-phase
  and leave-one-band-out PCA-16 linear probes. Every family has mean and fixed-seed
  target-shuffle controls; outer folds use matching grouped inner alpha selection.

The fixed 20-point leave-one-`Δ`-out split tests dense/local `Δ` interpolation, with
neighboring advances in training, not sparse-grid or out-of-range extrapolation.
`Δ=2πb (mod 2π)` is natural continuation; `Δ=0` is repeated-patch copy. The deferred
readout, predictor, and calibration scripts remain in `experiments/_archive/`.

## Results

P20 linear phase `R²` is `0.995–1.000`; linear target `R²` is `0.602–0.953` across all
nine bands. Linear advance `R²` is `0.517–0.911`. Quadratic target scores are negative at
b5/b6/b7/b15 (`-1.650/-3.759/-0.809/-6.461`), so there is no linear-null/nonlinear-
recovery claim. Token differences do not consistently improve advance decoding.

| band | phase linear | advance linear | target linear | target quadratic |
|---|---:|---:|---:|---:|
| 4 | 0.999 | 0.778 | 0.925 | 0.817 |
| 5 | 0.999 | 0.650 | 0.695 | -1.650 |
| 5.3 | 1.000 | 0.517 | 0.692 | 0.655 |
| 7 | 0.999 | 0.835 | 0.821 | -0.809 |
| 8 | 1.000 | 0.911 | 0.953 | 0.857 |
| 10.3 | 0.999 | 0.813 | 0.763 | 0.514 |

Frequency held-out-phase `R²` is `0.615` (p0) and `0.537` (P20); leave-one-band-out is
`0.341` and `0.024`. Shuffles are near zero. Geometry medians are `0.996` (p0) and
`0.958` (P20); capacity remains band-specific and does not imply forecast use.

## Figures

![Geometry](figs/geometry.png)

*Orange points mark natural `r<0.5` from Sec 1. Look for ring-fit or plane-continuity
changes at behavioral failures; these geometric comparisons are descriptive, not evidence
of forecast use or causation.*

![Capacity](figs/capacity.png)

*Open orange circles mark `model_r<0.5`. Compare probe `R²` with retention: high capacity
at low retention shows that decodability and forecast success can diverge, not that the
forecast head uses the code.*

![Decoding](figs/decoding.png)

*Compare P20 linear/quadratic bars with p0, mean, and shuffle controls on dense/local
leave-one-`Δ`-out interpolation. Positive held-out `R²` supports decodability only; open
triangles annotate p0 `R²<-2`. Full nine-band results are in the JSON.*

## How to run

```bash
make checkpoints
make
make clean
```

Artifacts are `outputs/{geometry,capacity,decoding}.json` and the PNGs above. Checkpoint
`google/timesfm-2.5-200m-pytorch`, context/horizon 512/32, seed 0.
