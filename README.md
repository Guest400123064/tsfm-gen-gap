# The Patch Grid Is Not Neutral

A surprisingly simple failure mode of time-series foundation models — and what tracing it end to end
reveals about how a TSFM represents and forecasts periodic signals.

**Status**: working paper — target: AI4TS workshop @ AAAI-27 (submissions due 2026-11-20;
4–7 pages + optional appendix, double-blind). This repository is kept anonymous during review.

## The story in one paragraph

TimesFM 2.5, a 200M-parameter model trained on O(100B) timepoints, catastrophically fails the
simplest forecasting task there is: continuing a pure tone. At integer cycles-per-patch (b = 5, 6)
the band retention collapses to 0.01–0.14, while a tone 0.3 cycles/patch away is forecast
near-perfectly — a razor-thin failure following the model's own patch lattice, on which a
one-line "repeat the last patch" baseline is optimal. We trace the computation end to end and
find that a pure tone is represented, at every stage of the stack, as a **2-D ring** — the phase
family traces a circle in a 2-D plane of the residual stream, one plane per band — and that the
head reads exactly one such plane per band (`R_b`), recoverable from the head weights alone. The
20 intermediate blocks implement a **trajectory-conditional transport**: each working band's
input ring is mapped onto its readout plane by its *own* clean linear isomorphism, but there is
no shared linear map — not even among working bands — and for degenerate (integer-b) content the
only nonlinearity at play is the FFN gates (attention mixing is a mathematical no-op). The
failure is then precisely located: supported bands' trajectories land their rings on `R_b`
(r ≈ 1.38·cos(P₂₀, R_b), R² = 0.89 across 17 bands); unsupported bands miss, along four graded
failure axes (plane routing, in-plane map distortion, readout convention, amplitude
calibration). The structure is a **support gap on the degenerate lattice**, not an architectural
blindness: causal interventions (re-embedding the ring into `R_b`) rescue the readout at any
stage, and a deterministic per-patch phase advance — making the degenerate content drift —
restores forecasting while incoherent noise of any strength below dominance does not. We scope
the analysis at the granularity of *The Shape of Addition* (ICML 2026): representation geometry,
one quantitative falsifiable prediction, causal steering — circuit-level localization and the
training-generation mechanism are stated as open gaps, with a controlled-model experiment
closing the training side.

## 1. The observation

| b | 4.0 | 5.0 | 5.3 | 6.0 | 8.0 |
|---|---|---|---|---|---|
| r | 1.01 | 0.14 | 0.99 | 0.006 | 1.00 |

TimesFM 2.5 (patch 32), pure tones at b cycles per 32-sample patch, context 512, horizon 32,
median forecast. `r` = per-band energy retention (1 = perfect continuation).

- **Razor-thin nulls**: r(6.0) = 0.006 but r(5.9) = 0.60 (half-width 0.02–0.06 band units);
  graded depth (b = 3, 12 are partial at 0.45–0.76, not destroyed).
- **The surviving set matches the patch divisors**: TimesFM keeps {1, 2, 4, 8, 16}; Chronos-Bolt
  (patch 16) keeps {2, 4, 8, 16} — each model's lattice follows its own patch size.
- **The failure is a misrouting, not a blanking**: the forecast keeps ~half the energy at the
  WRONG frequency (5.0 locks to 5.33 + 4.58); at 6.0 the output is bistable (phase-dependent).
- **Mixtures are infectious, graded by share**: co-present null-band power drags trained bands
  down (25 % share → 96 % retention; 50 % → 32 %), with partner-specific exceptions reported
  honestly. Mixture mechanics in the new geometric vocabulary are an open question (§8).
- **Benchmark blindness**: the failure occupies razor-thin frequency bands, so aggregate
  evaluation can miss it entirely; persistence beats the 200M model there. The risk recipe in
  physical units: periods `k·Δt/n` (TimesFM at 30-min sampling: 16 h, 8 h, 5.3 h, …).

## 2. The question

Not just *that* it fails — *how does TimesFM forecast a pure tone, and which component breaks
when it doesn't?* In the vocabulary we settled on: a general pure-tone forecast requires the
model to internally encode three quantities — the **frequency f** (which decides the routing),
the **phase φ** (the ring's angular coordinate), and the **per-patch advancement Δφ** (zero for
integer b, where the forecast degenerates to a copy). Lattice tones are the special case
Δφ ≡ 0 — the point where the computation is simplest and the model is worst.

## 3. The representation: rings and planes

- **The ring survives everywhere.** For every band, the 16-phase family traces a circle in a 2-D
  plane of the 1280-dim residual stream — at the tokenizer and at every block output, all the
  way to the head input. The centred ring radius never collapses; earlier drafts' "carrier
  collapse" was an origin-based measurement artifact: what grows mid-stack is the family's
  centre offset, which the last block re-centres (working bands 49 → 7.6; nulls 175 → 61 — the
  re-centring is shared machinery, not the differentiator).
- **The ring is a faithful phase encoding, up to a point.** The in-plane angular map
  (input phase → ring angle) is a clean rotation for working bands (residual 0.01–0.05) and for
  the partials (0.04–0.17); the deep nulls distort it (0.34–1.8) — order preserved, spacing
  squeezed (only b = 14/15 break the order itself).
- **Planes are per-band but not orthogonal.** Different bands' tokenizer families share 50–67 %
  of their norm (span coverage), revising the older "orthogonal rings" picture; what
  distinguishes bands is the plane's orientation relative to the readout.
- **The task's intrinsic geometry.** A pure-tone forecast is a circle map (S¹ → S¹, rotation by
  2πb); the minimal faithful representation of a circle with a linear rotation is a 2-D plane —
  the observed rings are the network's minimal model of the task's intrinsic topology (the
  modular-arithmetic circular-representation line: Nanda 2023; Kantamneni & Tegmark 2025). The
  input side is a delay embedding (patchify) — Takens-style, phase is in principle recoverable;
  what Takens does not explain is why the representation is *minimal* — that is an empirical
  fact we report, not a theorem we prove.

## 4. The readout: one plane per band, from weights alone

The head is pointwise (`silu(W h)`, no bias). In the small-signal regime the band-b energy is
`E_b(h) ≈ ¼ hᵀQ_b h` with `Q_b = (MW)ᵀB(MW)` (M = median-channel selection, B = band-b
projector) — **exactly rank 2 for every band**. Its top eigenspace `R_b` is the plane the head
reads for band b: recoverable from weights with no input data. (Sphere-constrained optimization
does NOT recover it — energy maximization saturates gates; the small-signal quadratic form is
the correct inverse, validated by near-exact energy prediction on working bands.) **R_b is a
smooth family over frequency**: on a 0.1-step grid the consecutive planes rotate uniformly
(cos ≈ 0.73, no structure at the integers) — the lattice holes are entirely transport-side, not
readout-side.

## 5. The transport: trajectory-conditional, no shared map

- **Per-band linear isomorphisms.** Every working band's transport from the tokenizer ring to
  the h20 ring is well approximated by its own linear map `J_b` (in-sample residual 0.03–0.16;
  in-plane a rotation + scale).
- **No shared map — not even among working bands.** Leave-one-band-out across working bands
  fails 20–50× worse than in-sample (2.4–8.7), and a working-fitted J predicts every held-out
  band lands nowhere near its readout plane — including bands that actually work (5.3, 3, 12):
  their real, nonlinear trajectories route correctly where the linear model predicts failure.
- **For degenerate content, all nonlinearity is the FFN gates.** Integer cycles/patch ⇒
  identical patches ⇒ attention mixing is a mathematical no-op (verified to 1e-5: RoPE touches
  only q/k, and a weighted average of identical values is the value) and the OV path is a shared
  linear map. For non-integer content attention participates (zeroing it kills drifting-band
  performance 0.67 → 0.14) — the advancement machinery involves attention.
- **Where the advancement lives is open (G4).** In the φ-parameterization the band-specific
  advancement 2πb hides in the angular map's intercept, confounded with the basis convention;
  the ψ-parameterization (last-patch phase) separates it.

## 6. Where it breaks: a support gap, four failure axes

- **The graded axis**: cos(P₂₀, R_b) — survivors 0.52–0.83, partials 0.41–0.84, nulls
  0.05–0.31. **The quantitative model**: r ≈ 1.38·cos(P₂₀, R_b) + 0.05·g_resid, R² = 0.891 over
  17 bands (cos alone 0.886). The failure is *located* by the geometry, not merely correlated.
- **Support gap, not smoothness gap.** The off-grid continuum routes fine (b = 5.3 is the
  cleanest band measured); failures concentrate at degenerate-slice points outside the training
  support. "The router interpolates badly" is the wrong metaphor: it generalizes along the
  drifting continuum and has holes on the lattice. (Training-support inference for the FM;
  causally confirmed in a controlled model — the surviving set equals diet ∩ divisors(patch)
  and flips under both diet and patch-size manipulations.)
- **Four failure axes** (which component breaks, graded by band):
  1. **Plane routing** — partials (5, 9, 12, 13): ring clean, in-plane map clean, readout plane
     exists; the trajectory just misses `R_b`.
  2. **In-plane map distortion** — deep nulls (6, 7, 10, 11, 14, 15): the angular map itself is
     squeezed (and for 14/15 the order breaks).
  3. **Amplitude calibration** — b = 12's residual deficit (plane aligns 0.84, yet r = 0.62):
     alive but attenuated; outside the two-axis geometric model.
  (A candidate fourth axis — a per-band "readout convention rotation" — measured out as a
  basis-convention artifact, not a learned component.)
- **A third loss term for the general case: advancement accuracy.** The two geometric axes
  explain the lattice failures (where the advancement is zero); off-grid bands keep the full
  ring + readout structure (verified at 5.1, 5.5, 6.5, 10.3, 14.5: clean rings, aligned planes
  0.70–0.86) yet underperform the geometric model's prediction — their deficit is the accuracy
  of the band-specific phase advancement 2πb (the off-grid envelope, r 0.99 at 5.3 → 0.32 at
  14.5). General form: r(b) ≈ alignment × in-plane fidelity × advancement accuracy — this is
  the upgraded G4.

## 7. Causal anchors

- **Same-input re-embedding** (rotate the ring plane onto `R_b` at any stage ≥ 1): r 0.13 →
  0.44–0.49, never re-corrupted downstream; the tokenizer stage cannot be re-pointed — the
  early blocks must do the rotation (their plane-divergence trace shows it happens by stage ≤ 5).
- **Knockout direction**: destroying a working band's plane alignment kills it (1.02 → 0.005).
- **Coherent vs incoherent perturbation**: a deterministic per-patch phase advance rescues the
  null (0.13 → 0.67, peaked at π/8–π/4 rad/patch) — the model CAN parse the 5-cycle waveform
  when it must rotate it; white noise at any SNR below dominance does nothing (it is averaged
  out by attention), and at dominant SNR it only destroys the tone. The failure is specific to
  *coherently degenerate* history.
- **Differential threshold**: the rescue dose is graded with null depth — partials flip at
  α ≈ 0.12–0.23, deep nulls at 0.28–0.50, and b = 11 never flips (r_max 0.28): plane rotation
  alone cannot rescue multi-component failures.

## 8. Scope and open gaps

**Scope** (the Shape-of-Addition benchmark, arXiv 2606.03645, ICML 2026): a
representation-geometry analysis with an analytically task-derived latent, one quantitative
falsifiable prediction (our R² = 0.89 model), causal steering with a differential threshold, and
an explicit limitations paragraph. We do NOT claim circuit-level localization or a
training-generation mechanism; the controlled-model experiments cover the generation side they
left open. Detailed mapping in `docs/related_work_draft.md`.

**Open gaps** (each with its intended experiment):

- **G1 — block-level localization.** The plane-rotation divergence appears by stage ≤ 5
  (correlational); no per-block causal evidence. → per-block 2×2 plane-JVP chain + intervention.
- **G2 — gate-level selectivity.** "The router decides" is an interpretation; the alternative is
  passive nonlinear dynamics. → FFN gate census along the collapsed curves.
- **G3 — training-side closure.** The FM's training distribution is unobserved; the diet
  causality is established only in the controlled model. → SimTFM reproduction of the routing
  structure under controlled diets.
- **G4 — advancement decomposition.** Where the band-specific 2πb lives (chain vs readout
  convention). → ψ-parameterization + intercept sequence vs b.
- **G5 — mixtures in the new vocabulary.** The mixture drag is graded by share but the
  partner-specific exceptions are unexplained; a two-tone mixture is a torus (S¹×S¹) task, so
  the 2-D-per-band structure may not compose. → mixture-family geometry measurement.

## Repository layout

- `README.md` — this document (the working paper skeleton).
- `docs/README.md` — document inventory and status.
- `docs/related_work_draft.md` — the related-work survey (groups + gaps + Shape of Addition).
- `docs/interp_tools_review.md` — the interpretability-tooling review (what we borrow, and why).
- `src/horizon/` — the probe harness (`probe.py`, `data.py`, `utils.py`, `model.py`).
- `experiments/` — numbered, one folder per experiment; figures reproducible with one command.
- The FM-side analysis (P17–P31) and its journal live in the parent project
  (`tsfm-freq-bias`, `experiments/16_fm_census/`).

## Roadmap (pre-submission, deadline 2026-11-20)

1. **Readout-plane continuity** — **DONE**: R_b is a smooth family over frequency, no lattice
   structure (the holes are transport-side).
2. **Off-grid census** — **DONE**: ring + readout structure confirmed at 5 off-grid bands;
   revealed the advancement-accuracy loss term (upgraded G4).
3. **P₂₀→R_b convention rotation** — **DONE**: measured out as a basis artifact; taxonomy is
   three axes + the advancement term.
4. **Advancement accuracy** (upgraded G4, minutes) — where the 2πb advancement lives and why
   its accuracy degrades with b: ψ-parameterization + the off-grid envelope fit.
5. **G3 SimTFM closure** — **DONE (P31)**: the alignment law transfers quantitatively
   (toy r ≈ 1.36·cos, R² = 0.958 vs FM 1.38·cos, 0.891) and causally (diet C flips band 4's
   alignment and retention together); scale gaps localized (the toy's linear head tolerates
   broken rings — candidate explanation for the absent razor).
6. **G1** block-level localization → **G2** gate census → **G5** mixtures, as writing budget
   allows.
7. **Writing** — draft sections 1–7 of the paper skeleton above; the limitations paragraph per
   the Shape-of-Addition format.
