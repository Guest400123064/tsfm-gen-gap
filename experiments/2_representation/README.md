# Group 2 — geometry, information, and use

## TLDR

Natural-continuation p0 rings are near-exact; p20 ring quality drops at failing bands and
correlates negatively with NMSE. The best of ring/PCA2/PCA4 beats the model's in-band
error on all 60 bands, but ring and PCA2 each fail at b=1; one pooled held-out-band reader
succeeds on only 17/60. The available code is band-local under this probe, not a shared
readout. A 20-band intervention finds near-unit local responses at 19/20 bands, with b15
as an exception; local head sensitivity alone does not explain the failure.

## What it does

- `natural_states.py`: one TimesFM 2.5 pass over 60 natural bands × 16 phases; caches
  last-token `p0/p5/p10/p15/p20` states, targets, and a context hash.
- `ring_geometry.py`: fits `c + a cos φ + b sin φ` on even phases and evaluates odd
  phases; reports R², radius, landmark fit, and Spearman association with natural NMSE
  under a contiguous-block bootstrap.
- `readout.py`: within-band and pooled readers from p20 state to target phasor, then
  synthesizes the 32-step waveform and scores NMSE. Readers: ring, PCA2, PCA4. The probe
  has no out-of-band energy; the primary comparison is model `E_in`.
- `intervene.py`: radial/tangent edits on 20 bands, ε ∈ {0.01,0.05,0.1}, with random
  in-plane/full-state/plane-normal controls and exact baseline checks.
- `reproject.py`: project p20 to the nearest landmark-fitted ring and rerun the deployed
  head; baseline versus reprojected NMSE.
- `plot_figure3.py`: Figure 3 and the intervention summary.

## Results

- p0 ring R² is 0.994–0.9996. p20 ranges from 0.384 to 0.999.
- p20 ring R² vs natural NMSE: ρ = -0.820, block-bootstrap 95% CI [-0.891, -0.660].
- Best-of-three within-band reader beats model `E_in` on 60/60 bands; ring and PCA2
  each 59/60; pooled held-out-band reader on 17/60 (28%). Branch B.
- At ε=0.05, median |radial gain| = 1.005 and |tangent phase| = 1.003; 19/20 bands are
  near unit, but b15 has tangent phase -0.690. Associations are ρ=-0.60/-0.40 and are
  underpowered at n=20.
- E6 ring reprojection: natural mean NMSE 0.284 baseline vs 0.297 reprojected; 22/60
  bands improve, but only 3/11 failing bands do. Projection alone does not repair.
- Within-band readers are upper bounds because they are trained per band. The pooled
  reader is the shared-code test.

## How to run

```bash
make checkpoints
make
```

Artifacts: `outputs/states.npz`, `outputs/geometry.json`, `outputs/readout.json`,
`outputs/intervention.json`, `outputs/figure3_summary.json`, `outputs/reprojection.json`,
`figs/figure3.png`, and `figs/reprojection.png`.

![Figure 3](figs/figure3.png)

![E6 ring reprojection](figs/reprojection.png)
