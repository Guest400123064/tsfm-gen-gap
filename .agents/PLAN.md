# Plan — unified experiment protocols

Branch: `experiment-design`, reset from the two backup commits to `f1dcf02`.

## Design contract

- Study TSFMs on controlled circle rotations; TimesFM 2.5 is the case study.
- Use one shared analysis grid: all integer bands 1–15 plus fixed near-integer contrasts
  4.5, 5.3, 6.5, 10.3; 16 initial phases; 20 advances on `0, 0.1π, ..., 1.9π`.
- The six display bands 4, 5, 5.3, 7, 8, 10.3 are illustrative panels only, not a sample.
- Dense behavior (141 bands) remains the discovery sweep. Dense geometry uses the same
  16 phases. All residual, capacity, decoding, intervention, and toy evaluation use the
  shared 19-band analysis grid.
- Restore intermediate-layer probes and the integer nonnatural-target copy control.
  Phase probes hold out wrapped actual last-patch phase, not initial phase.
- Intervention covers all analysis bands and checks deployed-path and zero-hook parity.
- Toy trains on bands {4,8} with random phase and advance, evaluates the shared grid,
  and reports three seeds. DFT is removed from maintained appendix targets.

## Documentation

Rewrite each experiment README without changing its concise report style. State why the
sample exists, stimulus equations, axes, train/test folds, controls, metrics, artifacts,
and claim boundaries. Update numbers only from newly generated artifacts.

## Verification

Run tests, ruff, ty, Makefile dry-runs, and all maintained experiments where compute
allows. Inspect regenerated figures. Review the diff, commit only tracked experiment
changes, leave `_archive/` untouched, and push the new branch.
