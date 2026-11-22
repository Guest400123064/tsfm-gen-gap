# Experiments

Four maintained groups cover behavior, full-waveform residuals, representation and
intervention, and supporting controls. Every group has a `README.md`, `Makefile`,
`scripts/`, and `outputs/`; `figs/` exists only where the group produces figures.

| group | paper section | experiments |
|---|---|---|
| `0_failure/` | §3, Appendix E | three-model 60-band × 20-advance NMSE sweep |
| `1_residual/` | §4, Appendices C–D | exact decomposition, per-band complex κ, and two-tone superposition |
| `2_representation/` | §5, Appendix F | ring geometry; within-band and shared phasor readers; 20-band intervention; ring reprojection |
| `3_appendix/` | not in current paper | spectral sanity check; aliasing null; sparse-band toy |

The build order is:

```text
0_failure → 1_residual → 2_representation; 3_appendix is independent
```

`1_residual` reads `../0_failure/outputs/forecasts.npz` and `sweep.json`.
`2_representation` additionally reads the frozen `sweep.json` and `decomposition.json`
for model `E_in`; it is not independent of the first two groups.

The behavior, residual, geometry, and reader artifacts are current. The intervention is a
local derivative response on the deployed natural path, not a circuit or a repair. Readers
are trained diagnostics, and local head sensitivity does not establish where the rotation
is computed. Group 3 is retained as a sanity check; the current paper does not use it as
evidence.

Conventions:

- Each script writes one JSON (and optional NPZ) under its group's `outputs/`.
- Each figure is produced by a plotting script and a Makefile target; no manual edits.
- Fixed seeds; reruns should be quantitatively similar.
- Use `../../.venv/bin/python` via the group Makefile.
- Keep the paper's claim boundary: decodability is not use, and a local intervention is
  not a causal circuit or a repair.
