# Group 2 — geometry, information, and use

## TLDR

Natural-continuation p0 rings are near-exact; p20 ring quality drops at failing bands and
correlates negatively with NMSE. Within-band phasor readers beat the model's in-band error
on all 60 bands, but a reader pooled across contiguous held-out bands does so on only 28%
of bands. The available code is therefore band-local, not a shared readout. A 20-band
intervention finds near-unit local responses even where the ring is distorted, so local
head sensitivity alone does not explain the failure.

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
- `plot_figure3.py`: Figure 3 and the intervention summary.

## Results

- p0 ring R² is 0.994–0.999. p20 ranges from 0.384 to 0.999.
- p20 ring R² vs natural NMSE: ρ = -0.820, block-bootstrap 95% CI [-0.891, -0.660].
- Within-band reader beats model `E_in` on 60/60 bands; pooled held-out-band reader on
  17/60 (28%). Branch B: information exists but is band-local.
- At ε=0.05, median |radial gain| = 0.997 and |tangent phase| = 0.998; the correlation
  with ring R² is weak (ρ = 0.15 and 0.07). Local responsiveness is not band-specific.
- Within-band readers are upper bounds because they are trained per band. The pooled
  reader is the shared-code test.

## How to run

```bash
make checkpoints
make
```

Artifacts: `outputs/states.npz`, `outputs/geometry.json`, `outputs/readout.json`,
`outputs/intervention.json`, `outputs/figure3_summary.json`, and `figs/figure3.png`.
`phase_advance_geometry` remains as an appendix probe.

![Figure 3](figs/figure3.png)
