# Group 2 — geometry, information, and use

## TLDR

Natural-continuation p0 rings are near-exact; p20 ring quality drops at failing bands and
correlates negatively with NMSE. The best of ring/PCA2/PCA4 beats the model's in-band
error on all 60 bands, but ring and PCA2 each fail at b=1. A shared cross-block reader
beats the model at 11/11 failing bands (median NMSE 0.330 vs 0.849), and beats both the
model and its shuffle control at 10/11; b=13.5 is the shuffle-control exception. At 0/24
working bands it beats the model (0.576 vs 0.013): a shared code exists but is coarse, and
the model is more precise where it succeeds. A 20-band intervention is near unit at 19/20
bands, with b=15 exceptional. Off-ring filtering improves all 60 bands and all 11 failing
bands, but only from 0.284 to 0.279 mean NMSE; the remaining error is consistent with an
on-ring gain/phase error.

## What it does

- `natural_states.py`: one TimesFM 2.5 pass over 60 natural bands × 16 phases; caches
  last-token `p0/p5/p10/p15/p20` states, targets, and a context hash.
- `ring_geometry.py`: fits `c + a cos φ + b sin φ` on even phases and evaluates odd
  phases; reports R², radius, landmark fit, and Spearman association with natural NMSE
  under a contiguous-block bootstrap.
- `readout.py`: within-band readers and a shared cross-block reader from p20 state to
  target phasor, then synthesizes the 32-step waveform and scores NMSE. The shared reader
  uses six folds over contiguous blocks of ten bands, has one set of weights per fold, and
  receives no band or phase input; the band is used only for synthesis and scoring.
- `intervene.py`: radial/tangent edits on 20 bands, ε ∈ {0.01,0.05,0.1}, with random
  in-plane/full-state/plane-normal controls and exact baseline checks.
- `reproject.py`: remove the off-ring p20 component with a least-squares harmonic filter
  on all 16 phases and rerun the deployed head; includes a random same-norm control.
- `plot_figure3.py`: geometry/reader summary, the intervention summary, and a b=7/b=8
  comparison of p20 phase states. Each example uses its own two-component PCA, with square
  panels and shared axis limits; the harmonic ring is fitted on even phases and odd phases
  are held out.

## Results

- p0 ring R² is 0.994–0.9996. p20 ranges from 0.384 to 0.999.
- p20 ring R² vs natural NMSE: ρ = -0.820, block-bootstrap 95% CI [-0.891, -0.660].
- Best-of-three within-band reader beats model `E_in` on 60/60 bands; ring and PCA2
  each 59/60. The shared reader beats the model on 11/11 failing bands and 0/24 working
  bands. It beats both the model and its shuffle control on 10/11 failing bands; at
  b=13.5, shared NMSE is 1.008 versus 0.489 for shuffle.
- At ε=0.05, median |radial gain| = 1.005 and |tangent phase| = 1.003; 19/20 bands are
  near unit, but b=15 has tangent phase -0.690. Associations are ρ=-0.60/-0.40 and are
  underpowered at n=20.
- Off-ring filtering: natural mean NMSE 0.284 baseline vs 0.279 filtered; 60/60 bands
  improve, including 11/11 failing, while a random same-norm control worsens to 0.329.
  The effect is real but small, and filtering is not a repair.
- Within-band readers are upper bounds because they are trained per band. The shared
  reader is the cross-band information test.

## How to run

```bash
make checkpoints
make
```

Artifacts: `outputs/states.npz`, `outputs/geometry.json`, `outputs/readout.json`,
`outputs/intervention.json`, `outputs/figure3_summary.json`, `outputs/reprojection.json`,
`figs/figure3.png`, `figs/ring_examples.png`, and `figs/reprojection.png`.

![b7/b8 ring comparison](figs/ring_examples.png)

![Geometry and readers](figs/figure3.png)

![Ring reprojection](figs/reprojection.png)
