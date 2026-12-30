# PLAN — §4 refresh: geometry, information, and use

> Historical pre-submission working note (November 2026). References below to
> `docs/blog/README.md`, superseded README banners, and early claim targets (e.g., probe
> wins at all failing bands, later corrected to 10 of 11) are outdated. Current sources of
> truth are `docs/paper/CameraReady2027.tex`, the root `README.md`, and
> `experiments/README.md` plus the group READMEs.

## Status

- `0_failure/` is current: 60 bands, 20 advances, 16 phases, three models, NMSE, raw
  forecasts, task-aware reference, Figure 1/2, Table 1.
- `1_residual/` is current: exact decomposition and per-band complex κ calibration from
  stored forecasts.
- `2_representation/` E0–E6 are complete: states, even/odd ring geometry, within/pooled
  readers, 20-band intervention, and Fourier off-ring filtering. The direct-32 reader was
  skipped. Old capacity/decoding/calibration scripts and outputs are deleted.
- `docs/blog/README.md` §4, abstract, introduction, §3 framing, Table 1, Figure 2,
  discussion, and limitations are refreshed. The root README and `docs/README.md` carry
  superseded banners. The archived `docs/paper/` is not part of this refresh.
- `0_failure/advance.json` and `census.json` are deleted. The old paper TeX/PDF remain
  archived and are not part of this refresh.

## Scope and central claim

The internal study is **TimesFM 2.5 only**. Do not add a Timestral/Chronos positive
control, architecture comparison, or “task is learnable” sentence. Cross-model behavior
stays in Table 1 as descriptive replication and in Limitations.

Core claim:

> For TimesFM 2.5, most failing bands track phase but apply a wrong band-level complex
> gain: one κ per band removes most held-out in-band error at six bands, one is partial,
> and four collapse. A coarse shared phasor code is recoverable across held-out bands and
> beats the model at every failing band. Ring distortion is mostly a symptom in directions
> the head ignores; no shared correction exists.

Do not claim:

- missing input / tokenizer as the cause;
- “not decoded” literally; use “not consistently used by the deployed forecast”;
- a circuit, a repair, or a universal TSFM mechanism;
- that Timestral “solves” the task or that the task is learnable by TSFMs in general.

## §4 flow

Each subsection makes one claim.

```text
4.1 C1. The input ring is intact.
    p0 phase rings are near-exact at every natural band; a p0 reader also beats model E_in.
    Rules out tokenizer/normalization loss at the input representation.

4.2 C2. Ring distortion is mostly a symptom.
    p20 ring R² is associated with NMSE, but removing the off-ring component changes mean
    NMSE by only 0.005, while a random same-norm edit changes it by 0.045. The distortion
    sits mostly in low-sensitivity directions; ring R² is symptomatic.

4.3 C3. Information is present, but the shared code is coarse.
    Within-band readers recover the target phasor. One pooled held-out-band reader beats
    the model at all 11 failing bands, but not at working bands where the model is precise.

4.4 C4. Most failures are a per-band complex miscalibration.
    One κ per band removes 79–97% of held-out in-band error at six bands; b11 is partial;
    b6/b13.5/b14/b15 collapse. No shared κ exists. Intervention responses are near unit at
    19/20 bands, consistent with a constant gain; they do not localize the layer.

4.5 Synthesis.
    The failure is a band-level state-to-forecast miscalibration, not missing input,
    missing information, or a locally disconnected head. Ring distortion is a symptom.
```

Caveat for C3: natural integer targets are copy. “Target decodable” means the phase
needed for the next target is recoverable; it does not mean the model computed rotation.

## Experiments

Run order: **E0 → E1/E2 → E4 → E3 → E5 → E6 → E7**.

### E0 — natural-state cache (all claims)

One TimesFM 2.5 forward pass on the exact 60 §3 bands, the same 16 natural `φ0` values,
context 512, horizon 32. Cache last-token `p0/p5/p10/p15/p20` states to
`2_representation/outputs/states.npz`.

- Reuse §3 TimesFM NMSE from `0_failure/outputs/sweep.json`.
- Store a hash of the contexts and assert exact match against §3.
- No controlled advances; natural only.
- All downstream §4 scripts read this cache, not fresh model passes.

### E1 — p0 geometry (C1)

- Fit first-harmonic ring on even phases; evaluate R² on odd phases.
- Record R², radius, phase-variance fraction.
- Include the landmark 0/4/8 fit as a robustness check.
- Expected: near-perfect at all bands. A fractional-band dip is a normalization artifact:
  report it and use p0 as the baseline.

### E2 — depth and failure association (C2)

- Run E1 on `p5/p10/p15/p20`.
- Spearman correlation of ring R² against natural NMSE.
- Block bootstrap over contiguous band ranges; report pooled, integer, and fractional.
- Report the same with the landmark fit.
- Use association language, not “predicts” or “causes.”

### E3 — within-band readers → in-band waveform error (C3)

- Train on even phases, test on odd phases.
- Readers: ring, PCA2, PCA4. Drop the quadratic reader.
- Primary readout: state → target phasor; synthesize with the test band:

  ```text
  y_hat(tau) = Re[z_hat exp(i 2 pi b tau / 32)]
  ```

- The synthesized probe has zero out-of-band energy by construction, while model NMSE
  includes `E_out`. Therefore:
  - primary comparison: probe NMSE vs **model `E_in`**;
  - secondary: probe NMSE vs model total NMSE, with the construction bias stated.
- Direct 32-sample reader is an optional upper-bound control, not the main evidence.
- Include shuffled-target and mean-predictor controls.
- Run at `p20` first; extend to earlier layers if useful.
- Comment: for working bands, a ring phasor→target phasor reader is essentially a 2×2
  real map, so ring and PCA2 should be close. Do not interpret small differences as
  distinct mechanisms.

### E4 — pooled reader and shared-code branch (C3)

- Pooled ridge: state → target phasor, trained on other bands.
- Hold out contiguous blocks of bands, not individual 0.25-spaced neighbors.
- Synthesize with the held-out `b`; score NMSE. `b` is used only by the synthesizer, not
  supplied as a reader input.
- Direct 32-sample pooled reader is a control.
- Branches:
  - **A:** pooled phasor reader beats the model's in-band error on failing held-out bands
    → a coarse shared code exists; the model is more precise on working bands.
  - **B:** within-band readers work but the pooled reader fails on failing bands →
    information is band-local; no shared coarse readout.
  - **C:** no reader beats the model's in-band error → information is degraded, not
    merely unused.
- Report the branch outcome even if it is C or B.

### E5 — intervention across bands (C4)

- About 20 bands spanning working and failing natural cells.
- `ε ∈ {0.01, 0.05, 0.1}` × ring radius.
- Radial/tangent edits plus random in-plane, random full-state, plane-normal controls.
- Baseline and zero-hook forecasts must match exactly.
- Per band: diagonal radial→gain and tangent→phase response, cross-term magnitude.
- Correlate response summaries with p20 ring R².
- Observed: median |radial gain| = 1.005, |tangent phase| = 1.003; b15 tangent phase
  is -0.690. Correlations with ring R² are -0.60 and -0.40 and are underpowered.
  Report this as a negative localization result.

### E6 — off-ring filtering (completed)

- Fit the ring on all 16 phases, replace each p20 state by its fitted value at its phase,
  and rerun the head; compare with a random same-norm edit.
- Observed: mean NMSE 0.284 → 0.279; all 60 bands improve, including 11/11 failing; random
  control 0.329. The effect is small; ring distortion is mostly in ignored directions.
- Appendix E.

### E7 — per-band κ calibration (completed, `1_residual`)

- For each failing natural band, fit one complex κ on even phases and apply it to odd
  phases; compare in-band error before/after.
- Observed: six calibration bands (79–97% reduction, median 90%), one partial (b11), four
  collapse (b6, b13.5, b14, b15). No shared κ.
- Uses true band/phase labels; in-band only; not a repair or layer localization.

### E8 — two-tone superposition (completed, `1_residual`)

- Feed two natural tones, two amplitude ratios, 16 phase pairs; compare actual joint
  coefficients with the sum of single-tone κ predictions.
- Observed: e_super 0.090/0.021/0.094 vs e_joint 0.624/0.515/0.269; shuffle 0.466/0.448/0.260.
  Approximate additivity, but inverse filter unstable (5.10/2.55/0.23). Not a repair.
- Appendix C.4.

## Analysis rules

- **Failure:** `NMSE > 0.5` is a descriptive cut only; it is not a natural boundary and
  must not carry a claim.
- **Reader fairness:** within-band readers know the band implicitly and are upper bounds.
  E4 is the shared-code test.
- **Same metric, in-band:** every reader claim must report waveform NMSE after phasor
  synthesis and compare it with model `E_in`, not only total NMSE. The probe emits only
  the target band, so its `E_out` is zero by construction; total-NMSE comparisons are
  descriptive and biased in the probe's favor.
- **Known `b`:** allowed only in the synthesizer, not as reader input. The model does not
  receive `b`; this is a diagnostic readout.
- **No repair:** probe readers are trained diagnostics, not inference-time corrections.
- **No architecture claim:** no cross-model internal comparison.

## Controlled advances

- Controlled `Δ` stays in §3 as an **out-of-distribution behavioral diagnostic**.
- Exact per-patch phase jumps are not natural continuation; do not make them the primary
  benchmark or the central claim.
- Advance decoding, integer non-copy decoding, and frequency-transfer probes leave the
  main text and go to the appendix, alongside controlled-Δ behavior.
- The main §4 evidence uses natural continuation only.

## Figure 2

One multi-panel figure:

- (a) band × layer heatmap of ring R².
- (b) p20 ring R² vs natural NMSE; integer/fractional marked.
- (c) model in-band error vs reader NMSE (ring, PCA4, pooled held-out), one point per
  band; show total model NMSE as a faint secondary marker.
- Intervention results as a compact inline table or numbers, not a fourth large panel.

## Text and 4-page budget

- §4.1 + §4.2: one subsection and Figure 2(a,b).
- §4.3: one subsection and Figure 2(c) plus a small table.
- §4.4: one subsection, κ summary and Appendix C.2 table reference.
- §4.5: one short synthesis paragraph.
- E6, full κ table, cross-band tables, advance probes, and residual details: appendix.
- Keep §3 behavior and Table 1. Do not add a Timestral paragraph in §4.

Limitations must state:

> The internal analysis uses one checkpoint, TimesFM 2.5. We do not establish that the
> geometry, probing, or intervention results generalize to other TSFMs, architectures, or
> training recipes. The cross-model behavior in Table 1 is descriptive.

## Legacy cleanup

Delete the old behavior artifacts instead of keeping compatibility shims:

- [x] Remove `experiments/0_failure/outputs/advance.json` and `census.json`.
- [x] Remove the `advance.json` dependency from `2_representation/Makefile`.
- [x] Remove the `advance.json` default and all uses from
      `2_representation/scripts/plot.py`; delete or rewrite figures that only used it.
- [x] Search the tracked tree and removed every reference from current READMEs and the
      draft. The archived paper TeX/PDF still contain old paths and are intentionally not
      regenerated in this pass.
- [x] Keep no fallback path: a missing new artifact is a build error, not a switch to the
      old behavior files.
- [x] Update `experiments/README.md` and `experiments/0_failure/README.md` after deletion.

## After §4: weaken controlled Δ in the earlier text

Do this only after E0–E5 and the §4 rewrite are complete.

- [x] Re-read the abstract, introduction, §2, and §3 for language that treats the
      controlled `Δ` grid as the main benchmark.
- [x] Frame controlled `Δ` explicitly as an out-of-distribution behavioral diagnostic;
      natural continuation remains the primary behavior slice.
- [x] Relabel Table 1 controlled rows as diagnostics; do not compare them as equivalent
      benchmarks.
- [x] Either move Figure B1 (`b × Δ` heatmap) to the appendix or add a caption that makes
      its controlled/OOD status unmistakable.
- [x] Remove any main-text claim that rests only on controlled-Δ performance.
- [x] Recheck that the final core claim depends only on natural continuation, p0/p20
      geometry, reader NMSE vs model `E_in`, and intervention.

## Superseded artifacts and inconsistencies

Mark old values as superseded; do not mix them with the new flow:

- `2_representation/geometry.png`, `capacity.png`, `decoding.png`, `intervention.png`,
  and their JSON outputs are old 150/19/9/8-band protocols.
- Old §4 numbers: 150-band geometry, p20 target R² 0.469–0.953, nine-band decoding,
  eight-band intervention.
- Do not carry these old values into §4; recompute E2 or mark them superseded:
  - ρ = 0.907 vs 0.912 in the old residual/representation prose;
  - Δ-linear probe ρ = 0.0;
  - integer non-copy R² = 0.861 vs 0.871.
- `phase_advance_geometry.py` and `ring_depth.py` were removed as stale or superseded
  probes.
- Old `1_residual` associations/joins are gone; new `1_residual` output is current.

## Acceptance checklist

- [x] E0 cache exactly matches §3 contexts and reuses §3 NMSE.
- [x] E1/E2 ring fits use even/odd phases and report block-bootstrap CIs.
- [x] E3 readers produce waveform NMSE and compare it with model `E_in`, not only total
      NMSE.
- [x] E4 pooled phasor reader uses contiguous held-out bands and reports Branch A/B/C.
- [x] E5 runs about 20 bands with controls and exact baseline checks.
- [x] E7 κ artifact, Makefile target, and test exist.
- [x] Figure 2 inspected after rendering.
- [x] §4 rewritten in one section with C1–C4 and no Timestral/Chronos internal claims.
- [x] Limitations contain the single-checkpoint sentence.
- [x] Old numbers marked superseded or removed.
- [x] `advance.json` / `census.json` and all their dependencies are deleted.
- [x] Post-§4 pass weakened controlled-Δ language in the abstract, introduction, §3,
      Table 1, Figure 2, discussion, and limitations.
- [x] `pytest`, ruff, and Makefile dry-runs pass.
