# PLAN — a complete negative-result paper

**Implementation status:** completed. The maintained artifacts now include five-layer
probing, the integer nonnatural control, eight-band intervention, and the three-seed toy.
Validation: 113 tests, ruff, ty, and Makefile dry-runs pass. The five-page PDF (four-page
main text plus appendix/references) was preview-compiled with temporary package stubs;
the official compile still requires the missing `newtxtext` and `placeins` packages.

## 0. Central claim and manuscript contract

**Title:** *Time Series Foundation Models Generalize with Holes on Circle Rotations*.

The paper studies structured, non-uniform generalization on an elementary controlled
function class. It does not claim training dynamics, a causal circuit, a universal
mechanism, or a successful repair. “In the process of generalization” is prohibited:
there is no checkpoint-trajectory evidence. Continuous intervention responses do not rule
out band-specific lookup mappings.

The evidence chain is:

1. **Failure:** TimesFM 2.5 succeeds and fails at interleaved bands in a dense controlled
   sweep; frequency and integer status are associated with failure but do not determine
   it. A small cross-model census is behavioral replication only.
2. **Output phenotype:** exact residual decomposition shows heterogeneous gain, phase,
   and out-of-band error, not one universal output collapse.
3. **Representation:** last-block ring distortion tracks failure, but predictive
   information remains decodable. Geometry, capacity, and decodability are distinct.
4. **Use and local repair:** the forecast head remains locally responsive to fitted-ring
   directions with band-dependent gain; bounded two-parameter calibration does not
   recover the rotation. This argues against complete information absence and a locally
   disconnected head, without proving algorithmic generalization or excluding every fix.
5. **Implication:** controlled generative tasks are measurement instruments. Independent
   control of band, phase, and advance exposes residual and representational structure
   hidden by aggregate real-world scores. They complement, not replace, benchmarks.

Presentation follows the negative-results guidance in
https://jngr5.com/jngr/without_hurting_publication_chances/: contribution as insight,
methodological rigor, diagnostic analysis, neutral language, explicit boundaries, and a
balanced conclusion. Do not apologize for the absence of a repair.

## 1. Required experiment and code changes

### 1.1 Align experiment order with the paper

Rename the maintained groups and update every Makefile, test, README, and reference:

- `0_failure/` stays unchanged in role: behavior and controlled advance sweep.
- `2_residual/` becomes `1_residual/`.
- `1_representation/` becomes `2_representation/`.
- `3_appendix/` stays appendix-only.
- `_archive/` remains untracked local reference and is never used as paper evidence.

Use the smallest consistent reorganization. Do not introduce a new framework or result
schema. Merge duplicate plotting and state-capture code where doing so removes real
duplication; do not merge distinct experiments merely to reduce file count. Remove the
DFT experiment from maintained targets/docs. Fold spectral and aliasing controls into one
appendix group. Keep unbounded calibration only as a diagnostic within calibration, not
as an independent narrative section.

### 1.2 Add intermediate-layer robustness control

Extend the existing decoding experiment rather than creating a parallel probe stack:

- Capture last-token states from tokenizer `p0`, selected intermediate blocks
  `p5/p10/p15`, and final block `p20` on the deployed running-stat revin path.
- Reuse the existing nine bands (`4,5,5.3,6,7,8,10,10.3,15`), 20 advances, and 16 phases.
- Decode advance `[cos Delta, sin Delta]` and true next-window phasor with the existing
  linear protocol and leave-one-advance-out split. Existing final-state phase, quadratic,
  token-difference, and frequency results remain available but are appendix controls.
- Validate zero bookkeeping errors, finite outputs, fold alignment, and exact natural
  integer/copy semantics. Add focused tests to existing test files.
- Report whether target/advance decodability persists before `p20`; do not infer where
  rotation is computed from probe scores alone.

### 1.3 Consolidate all existing intervention artifacts

The current canonical intervention covers four bands; additional existing artifacts add
b8, b8.9, b6, and b10. The combined maintained run must cover eight distinct bands:

- working: `4,5.3,8`;
- failing: `5,6,7,8.9,10`;
- 16 phases; epsilon `0.01,0.05,0.1` ring radii; central differences;
- radial/tangent directions plus random in-plane, full-state, and plane-normal controls.

The response is band-dependent (approximately 1 at b5/b10/b8.9, compressed at b7, and
weaker at b6). Never summarize it as a universally intact head. Preserve baseline and
zero-hook consistency checks. Keep natural-continuation scope explicit. Calibration keeps
held-out odd-phase evaluation, bounded local fits, random and shuffled-target controls;
unbounded results only illustrate residual tradeoffs.

### 1.4 Redesign the appendix toy as a controlled reproduction

Retain a toy appendix section, but remove the window sweep and DFT toy. Use the existing
raw-waveform `SimTFM` and shared data/probe utilities:

- Train on sparse band support `{4,8}`, sampling phases and per-patch advances broadly so
  the training signal is rotation rather than integer-natural copy; use at least three
  fixed training seeds and report variability.
- Evaluate natural continuation on integers `1..15` plus `5.3,10.3`, with held-out phases.
- Evaluate controlled natural and nonnatural advances at training and held-out bands so
  integer natural copy cannot be confused with rotation information.
- Measure retention, phasor error, final-state ring fit, and held-out target-phasor
  decoding using the same train/test logic as the main probe where practical.
- The intended question is whether a minimal sparse-support model can reproduce the
  coexistence of non-uniform forecasts, usable state structure, and target decodability.
  Report the outcome even if it does not. Do not infer TimesFM's training data or cause
  from the toy.

No new dependencies, broad architecture search, or training-dynamics claim.

## 2. Probe and data protocol that must be explicit

For every experiment README, document data generation, target construction, sample axes,
fit/evaluation split, controls, and exactly what a positive/negative result licenses.

Main controlled stimuli are

```text
x_j(tau) = sqrt(2) cos(2*pi*b*tau/32 + phi_0 + j*Delta)
```

with 32 samples per patch, context 512, horizon 32, and natural
`Delta = 2*pi*b mod 2*pi`. Natural integer continuation is also copy; the 20-advance grid
is therefore essential, not optional. At nonnatural advances the true target phasor is
the last-input phasor multiplied by `exp(i*Delta)`.

Probe protocol:

- Phase target: last-input phase; leave-one-phase-out within band. This tests phase
  availability only.
- Advance target: `[cos Delta,sin Delta]`; leave-one-advance-out within band. This tests
  dense/local interpolation on the fixed grid, not sparse or out-of-range extrapolation.
- Target phasor: true next-window coefficient; leave-one-advance-out within band. For
  integer bands, nonnatural cells distinguish target information from copied input.
- Frequency: shared probe with held-out phases and leave-one-band-out; report negative
  transfer without claiming absence of any frequency code.
- PCA, scaling, ridge, and alpha selection must be training-fold controlled. Document the
  existing limitation that outer-fold PCA/scaling are not refit inside inner alpha CV.
- Mean and fixed-seed shuffled-target controls accompany probe families. Quadratic probes
  are negative controls under this implementation, not evidence of nonlinear absence.
- Decodability is not model use. Only direct intervention supports local causal response.

## 3. Manuscript and documentation order

Rewrite the root README as the canonical manuscript and then write the actual four-page
`docs/paper/AnonymousSubmission2027.tex`; it is currently only the AAAI template.

Main text:

1. Introduction and controlled rotation task.
2. Failure identification.
3. Residual structure.
4. Geometry and capacity.
5. Probing, intermediate-layer robustness, intervention, and bounded calibration.
6. Practical implications, scope, and balanced conclusion.

Main figures: behavior; residual/geometry; decoding/intervention. Keep calibration compact.
Appendix:

1. Full behavior and cross-model evidence.
2. Full probing and intermediate-layer controls.
3. Full residuals, eight-band intervention, and calibration diagnostics.
4. Spectral/aliasing controls and the redesigned toy reproduction.

Update `experiments/README.md`, every maintained group README, `docs/README.md`, figure
maps, and reproduction commands. Expand READMEs beyond summaries: all designs and splits
must be reproducible without reading scripts. Keep claims synchronized with artifacts.

## 4. Verification and acceptance

- Preserve user changes; do not reset, commit, or delete `_archive/`.
- Run focused tests after code movement, then `uv run pytest -q`, `uv run ruff check .`,
  and `uv run ty check`.
- Run inexpensive generation paths end to end where feasible; do not claim refreshed
  model results unless the corresponding scripts actually ran. Existing numeric claims
  must remain tied to existing artifacts, with new experiments clearly marked pending
  until outputs exist.
- Inspect generated figures after any plotting changes.
- Compile the paper if a LaTeX toolchain is available; otherwise report that limitation.
- Review the final diff against this plan: no lookup-table exclusion, training-dynamics,
  universal-head, probe-as-use, or repair claim; no stale paths or stale old section order.
