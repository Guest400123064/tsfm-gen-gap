# Experiments

Four maintained groups cover behavior, full-waveform residuals, representation and
intervention, and appendix controls. Every group has a `README.md`, `Makefile`,
`scripts/`, `outputs/`, and `figs/`.

| group | paper section | experiments |
|---|---|---|
| `0_failure/` | §1 Failure | pure-tone census; dense 141-band × 20-advance sweep |
| `1_residual/` | §2 Residual structure | natural/advance decomposition; copy reference; descriptive joins |
| `2_representation/` | §3 Geometry and capacity; §4 probing, intervention, calibration | ring geometry; capacity; linear/quadratic/layer decoding; eight-band intervention; bounded calibration |
| `3_appendix/` | Appendix | spectral sanity; aliasing null; sparse-band toy reproduction |

The directory numbers follow the paper order: failure → residual → geometry/probing. The
**build order** is different because `1_residual` consumes frozen artifacts from the
representation group:

```text
0_failure → 2_representation → 1_residual → 3_appendix
```

`1_residual` reads `../0_failure/outputs/advance.json`,
`../2_representation/outputs/capacity.json`, and
`../2_representation/outputs/decoding.json`; a missing frozen artifact is a build error,
not a fallback.

All maintained artifacts are current. The decoding JSON includes intermediate layers
`p5/p10/p15` and the integer nonnatural target summary; the intervention JSON is the
canonical eight-band run; the appendix includes the three-seed toy reproduction. Claims
remain bounded: layer decoding does not locate the rotation, the intervention is a local
response and not a causal circuit, and the toy does not reproduce TimesFM's interleaved
failures.

`_archive/` holds the pre-refactor numbered experiments, superseded groups, and the
deferred readout/predictor/calibration analysis. It is local reference material and is not
maintained or run by the new Makefiles.

Conventions:

- Each script writes one JSON (and optional NPZ) under its group's `outputs/`.
- Each figure is produced by a `plot.py` target; no manual edits.
- Fixed seeds; reruns should be quantitatively similar.
- Use `../../.venv/bin/python` via the group Makefile.
- Keep the paper's claim boundary: decodability is not use, and a local intervention is
  not a causal circuit or a repair.
