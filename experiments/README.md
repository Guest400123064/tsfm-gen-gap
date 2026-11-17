# Experiments

Four maintained groups cover behavior, full-waveform residuals, representation and
intervention, and appendix controls. Every group has a `README.md`, `Makefile`,
`scripts/`, and `outputs/`; `figs/` exists only where the group produces figures.

| group | paper section | experiments |
|---|---|---|
| `0_failure/` | §3 Behavior | three-model 60-band × 20-advance NMSE sweep |
| `1_residual/` | Appendix C | exact decomposition and per-band complex κ calibration from stored forecasts |
| `2_representation/` | §4 Geometry, information, use | ring geometry; within/pooled phasor readers; 20-band intervention; ring reprojection |
| `3_appendix/` | Appendix | spectral sanity; aliasing null; sparse-band toy reproduction |

The build order is:

```text
0_failure → 1_residual → 2_representation; 3_appendix is independent
```

`1_residual` reads `../0_failure/outputs/forecasts.npz` and `sweep.json`.
`2_representation` additionally reads the frozen `sweep.json` and `decomposition.json`
for model `E_in`; it is not independent of the first two groups.

The behavior, residual, geometry, and reader artifacts are current. The local
intervention is a derivative response on the deployed natural path; it is not a circuit
or a repair. The appendix includes the three-seed toy reproduction. Claims remain bounded:
readers are trained diagnostics, and local head sensitivity does not establish where the
rotation is computed.

`_archive/` holds the pre-refactor numbered experiments, superseded groups, and the
deferred readout/predictor/calibration analysis. It is local reference material and is not
maintained or run by the new Makefiles.

Conventions:

- Each script writes one JSON (and optional NPZ) under its group's `outputs/`.
- Each figure is produced by a plotting script and a Makefile target; no manual edits.
- Fixed seeds; reruns should be quantitatively similar.
- Use `../../.venv/bin/python` via the group Makefile.
- Keep the paper's claim boundary: decodability is not use, and a local intervention is
  not a causal circuit or a repair.
