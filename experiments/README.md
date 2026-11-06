# Experiments

Four maintained groups cover behavior, representation, full-waveform residuals, and
appendix controls. Every group has a `README.md`, `Makefile`, `scripts/`, `outputs/`, and
`figs/`.

| group | paper section | experiments |
|---|---|---|
| `0_failure/` | §1 Behavior | pure-tone census; dense 141-band × 20-advance sweep |
| `1_representation/` | §2 Representation | ring geometry; capacity; linear/quadratic decoding |
| `2_residual/` | §3 Residuals | natural/advance decomposition; copy reference; descriptive joins |
| `3_appendix/` | Appendix | spectral sanity; DFT control; raw toy; aliasing control |

`_archive/` holds the pre-refactor numbered experiments and the superseded
`1_anatomy`/`2_probing` groups, including the deferred readout, predictor, and calibration
analysis. It is local reference material and is not maintained or run by the new
Makefiles. The old tests that imported those scripts are archived with them.

Conventions:

- Each script writes one JSON (and optional NPZ) under its group's `outputs/`.
- Each figure is produced by a `plot.py` target; no manual edits.
- Fixed seeds; reruns should be quantitatively similar.
- Use `../../.venv/bin/python` via the group Makefile.
