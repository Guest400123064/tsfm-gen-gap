# Group 1 — representation

## TLDR

`p20` ring distortion is strongly associated with forecast failure, but high capacity
and held-out decoding persist at failing bands. Last-patch phase and the true
next-window phasor are linearly decodable at all nine tested bands. These probes show
decodability, not model use.

## What it does

- `geometry.py`: 150 bands, 32 phases, harmonic ring fits on held-out phases.
- `capacity.py`: `p0`/`p20` landmark and fold-safe PCA2/PCA4 capacity contrast.
- `decoding.py`: nine bands × 20 advances × 16 phases on the deployed running-stat
  revin path. Linear and train-fold-PCA-16 quadratic probes decode last-patch phase,
  advance `Δ`, and the true next-window phasor. Frequency uses shared held-out-phase and
  leave-one-band-out PCA-16 linear probes. Every family has a mean and fixed-seed
  target-shuffle control; outer folds use matching grouped inner alpha selection,
  although PCA and scaling are not refit inside each inner fold.

The fixed 20-point leave-one-`Δ`-out split tests dense/local `Δ` interpolation, with
neighboring advances in training. It does not test sparse-grid or out-of-range
extrapolation. `Δ=2πb (mod 2π)` is natural continuation; `Δ=0` is repeated-patch copy.
The deferred readout, predictor, and calibration scripts remain in `experiments/_archive/`.

## Results

`p20` harmonic ring `R²` is 0.426 at b5, 0.205 at b6, 0.252 at b7, and `-1.033` at b15.
Working bands are much more regular: 0.992 at b4, 0.995 at b8, and 0.981 at b5.3. Across
19 natural bands, ring `R²` and retention have Spearman `ρ=0.912`.

Geometry and capacity diverge. `p20` PCA4 target `R²` is 0.999 at b5 and 0.969 at b7;
PCA2 is 0.962 and 0.702. A distorted ring can keep high variance capacity.

Selected bands are shown below; the full nine-band table is in `decoding.json`:

| band | phase linear | advance linear | target linear | target quadratic |
|---|---:|---:|---:|---:|
| 4 | 0.999 | 0.778 | 0.925 | 0.817 |
| 5 | 0.999 | 0.650 | 0.695 | -1.650 |
| 5.3 | 1.000 | 0.517 | 0.692 | 0.655 |
| 7 | 0.999 | 0.835 | 0.821 | -0.809 |
| 8 | 1.000 | 0.911 | 0.953 | 0.857 |
| 10.3 | 0.999 | 0.813 | 0.763 | 0.514 |

`p20` linear phase decoding is `0.995–1.000`; linear advance is `0.517–0.911`; direct
linear target decoding is `0.602–0.953`. The quadratic probe is worse at all nine bands,
with negative target scores at b5/b6/b7/b15
(`-1.650/-3.759/-0.809/-6.461`) and a largest shuffle magnitude of `-0.4145`. It is a
negative control, not a nonlinear-recovery test.

Linear token differences never improve advance decoding. Quadratic differences are
positive at 8/9 bands and beat `p20` quadratic at 5/9; the `p0` difference reaches
`0.999` at b5.3 and b10.3. This is band-specific nonlinear decodability, not a
consistent improvement.

Frequency held-out-phase `R²` is `0.615` (`p0`) and `0.537` (`p20`). Leave-one-band-out
is `0.341` and `0.024`. The shared linear frequency probe therefore does not transfer to
a held-out band, especially at `p20`. This is a probe-level negative result, not proof
that no transferable frequency code exists.

## Figures

![Geometry](figs/geometry.png)

*Orange points mark natural `r<0.5` from Section 1. Ring distortion and plane continuity
are descriptive; they do not show forecast use or causation.*

![Capacity](figs/capacity.png)

*Open orange circles mark `model_r<0.5`. High probe capacity at low retention shows that
decodability and forecast success can diverge, not that the forecast head uses the code.*

![Decoding](figs/decoding.png)

*Compare `p20` linear/quadratic bars with `p0`, mean, and shuffle controls on dense/local
leave-one-`Δ`-out interpolation. Positive held-out `R²` supports decodability only; open
triangles annotate `p0` `R²<-2`. Full nine-band results are in the JSON.*

## How to run

```bash
make checkpoints
make
make clean
```

Artifacts are `outputs/{geometry,capacity,decoding}.json` and the PNGs above. Checkpoint
`google/timesfm-2.5-200m-pytorch`, context/horizon 512/32, seed 0.
