# Experiments

Four groups, one per paper section plus appendix. Every group has a `README.md`,
`Makefile`, `scripts/`, `outputs/`, and `figs/`.

| group | paper section | experiments |
|---|---|---|
| `0_failure/` | §1 Function class and the failure | pure-tone census; phase-advance stress test |
| `1_anatomy/` | §2 Anatomy | tokenizer/last-layer geometry; readout subspace |
| `2_probing/` | §3 Probing | capacity/landmark; sufficient statistics; probe predictor |
| `3_appendix/` | Appendix | spectral sanity; DFT control; raw toy; aliasing control |

`_archive/` holds the pre-refactor numbered experiments. It is kept for reference and
is not maintained or run by the new Makefiles. The old tests that imported those
scripts are archived with them.

Conventions:

- Each script writes one JSON (and optional NPZ) under its group's `outputs/`.
- Each figure is produced by a `plot.py` target; no manual edits.
- Fixed seeds; reruns should be quantitatively similar.
- Use `../../.venv/bin/python` via the group Makefile.
