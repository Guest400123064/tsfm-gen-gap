# The Patch Grid Is Not Neutral

Annoyingly simple failure modes of time-series foundation models.

**Status**: working paper — target: AI4TS workshop @ AAAI-27 (submissions due 2026-11-20;
4–7 pages + optional appendix, double-blind). This repository is kept anonymous during review.

## The claim

We report a counter-intuitive failure mode of pretrained time-series foundation models (TSFMs).
The task could not be simpler: the input is a clean periodic signal, and the correct forecast is
the continuation of the last patch — a one-line baseline (repeat the last 32 points) achieves
essentially zero error. Yet TimesFM 2.5, a 200M-parameter transformer trained on O(100B)
timepoints, fails on it: when the signal completes an integer number of cycles per patch (e.g.
5 or 6 cycles per 32-sample patch), the forecast's band retention collapses from ≈1 to
0.01–0.14, while a tone 0.3 cycles/patch away (b = 5.3) is forecast near-perfectly. The failure
is razor-thin in frequency and follows the model's own patch lattice — Chronos-Bolt (patch 16)
fails on a different, patch-16-aligned set — which ties it to the patch-based design rather than
to any particular dataset or model.

This is **at least one failure mode — a surprisingly simple one**. We trace its mechanism end to
end: it lives in the representation geometry of a slice of input space that training barely
touches; its seed is generic to the architecture's initialization, and its amplification and
routing are trained. The lesson we draw is broader than the failure itself: coverage in the
representation space induced by patching has lattice-shaped holes, and interpolation across them
breaks. A second, orthogonal factor compounds the picture: in a controlled setting,
target-function complexity can disagree with performance even when the training distribution
covers the task. We conclude that forecasting behavior is an interaction of architecture,
dataset, and learning dynamics, and argue that coverage should be scrutinized on the
discretization lattice, not in frequency mass.

## The phenomenon in one table

TimesFM 2.5 (patch 32), pure tones at `b` cycles per 32-sample patch, context 512, horizon 32,
unit power, median forecast. `r` = per-band energy retention (1 = perfect continuation).

| b      | 4.0  | 5.0  | 5.3  | 6.0   | 8.0  |
|--------|------|------|------|-------|------|
| r      | 1.01 | 0.14 | 0.99 | 0.006 | 1.00 |

- **Razor-thin nulls**: r(6.0) = 0.006, but r(5.9) = 0.60 and r(6.1) = 0.61 (half-width
  0.02–0.06 band units). The nulls have finite width and graded depth: b = 3 and 12 are partial
  (r ≈ 0.45–0.76), not fully destroyed.
- **The surviving set matches the patch divisors**: TimesFM keeps {1, 2, 4, 8}; Chronos-Bolt
  (patch 16) keeps {2, 4, 8} and drops 1 — each model's lattice follows **its own patch size**.
- **The failure is a misrouting, not a blanking**: the forecast keeps ~half the energy at the
  WRONG frequency (5.0 locks to 5.33 + 4.58); at 6.0 the output is bistable (phase-dependent
  branch selection).
- **Mixtures are not linear**: the bands are orthogonal in function space and patch-local, yet
  co-present null-band power can drag trained bands down, graded by the null's share (25 % share
  → 96 % retention; 50 % → 32 %). The interference is partner-specific, however — some nulls
  raise the trained band instead — and only the within-mixture dose is monotone.
- **The failures occupy razor-thin frequency bands**, so a random test set is unlikely to land on
  them — one way aggregate benchmarks can miss them entirely. Persistence beats the
  200M-parameter model on them.
- **A controlled analogue, with a graded law.** In a small transformer trained on single-tone
  corpora, the surviving set reproduces exactly (diet ∩ patch divisors, flipping under both diet
  and patch-size manipulations), and unsupported bands degrade to a level that tracks their
  distance to the nearest trained drifting tone — a **distance-to-support law**. The toy model
  does NOT reproduce the razor depth: its notches at unsupported integers are shallow. The
  catastrophic collapse therefore requires the scale or data diversity of the FMs — an honest
  scale gap (§5).

## The mechanism chain (current: confirmed claims, then open gaps)

One question organizes this section: **how does TimesFM 2.5 forecast a pure tone, and which
component breaks when it fails.** Everything below is measured on the 200M checkpoint (journal
P17–P26); each claim is stated in the necessity/sufficiency language of the final review.

**Confirmed.**

1. **The transport is trajectory-conditional; there is no shared linear map — not even among
   working bands.** The forecast is computed by a shared nonlinear chain (tokenizer → 20 blocks →
   pointwise head) that maps each band's input ring along that band's own trajectory. Every
   working band's transport is well approximated by its *own* linearization J_b (in-sample
   3–16 %; in-plane angular residual 0.01–0.05), but the linearizations are not shared:
   leave-one-band-out across working bands fails 20–50× worse than in-sample, and a
   working-fitted J predicts every held-out band lands nowhere near its readout plane.
   "Frequency-dependent" is accurate only as shorthand for trajectory-dependence indexed by the
   waveform.
2. **For degenerate content, all nonlinearity is the FFN gates.** Integer cycles/patch ⇒
   identical patches ⇒ attention mixing is a mathematical no-op (verified to 1e-5; RoPE touches
   only q/k, and a weighted average of identical values is the value) and the OV path is a shared
   linear map. The only content-dependent nonlinearity is the 20 FFNs' SiLU gates. For
   non-integer content attention participates (zeroing it kills drifting-band performance).
3. **The head reads one 2-D plane per band, recoverable from weights alone.** The band-b readout
   is R_b, the (exactly rank-2) top eigenspace of the weight-derived quadratic form
   Q_b = (MW)ᵀB(MW). No input data needed. (Sphere-constrained optimization does NOT recover it
   — energy maximization saturates gates; the small-signal quadratic form is the correct
   inverse.)
4. **Success = the trajectory lands the ring on R_b.** cos(P₂₀, R_b) is the graded axis:
   survivors 0.52–0.83, partials 0.41–0.84, nulls 0.05–0.31. The ring itself never collapses —
   the "carrier collapse" of earlier drafts was an origin-based measurement artifact: the
   centred ring radius survives at every layer for every band; what grows mid-stack is the
   family's centre offset (re-centred by the last block — shared machinery, not the
   differentiator).
5. **The failure decomposes into two components.** Partials (b = 3, 5, 9, 12, 13): tokenizer
   ring clean, in-plane angular map clean (residual 0.04–0.17), readout plane exists — the
   failure is routing only (the plane misses R_b). Deep nulls (b = 6, 7, 10, 11, 14, 15):
   routing fails AND the tail representation breaks (angular map distorted 0.34–1.8; states in
   the head's saturated regime).
6. **The failure structure is a support gap, not a smoothness gap.** The off-grid continuum
   routes fine (b = 5.3 is the cleanest band measured); failures concentrate at degenerate-slice
   points outside the training support. "The router interpolates badly" is the wrong metaphor:
   it generalizes along the drifting continuum and has holes on the lattice.

**Causal anchors.** The plane misalignment is causal: same-input re-embedding of the ring into
R_b lifts r at any stage ≥ 1 (0.13 → 0.44–0.49; never re-corrupted downstream; the tokenizer
stage cannot be re-pointed — the early blocks must do the rotation); destroying a working band's
plane alignment kills it (1.02 → 0.005); a deterministic per-patch phase advance rescues the
null (0.13 → 0.67) while white noise at any SNR below dominance does nothing.

**Open gaps (each with its intended experiment).**

- **G1 — block-level localization.** The plane-rotation divergence appears by stage ≤ 5
  (correlational trace); no per-block causal evidence. → per-block 2×2 plane-JVP chain +
  intervention at the identified block.
- **G2 — gate-level selectivity.** "The router decides" is an interpretation; the alternative is
  passive nonlinear dynamics. → FFN gate census: which gates respond band-selectively along the
  collapsed curves.
- **G3 — training-side closure.** "Training support" for the FM is inferred (data recipe +
  controlled-model causality); the FM's training distribution is unobserved. → SimTFM
  controlled-diet reproduction of the routing structure.
- **G4 — advancement decomposition (non-integer bands).** The isomorphism and the band-specific
  phase advancement 2πb are confounded in the φ-parameterization (the advancement hides in the
  angular-map intercept). → ψ-parameterization (last-patch phase) + intercept sequence vs b.

## Scope and granularity (the Shape-of-Addition benchmark)

We scope the paper at the granularity of *The Shape of Addition* (ICML 2026,
arXiv 2606.03645): a representation-geometry analysis with an analytically task-derived latent
(the phase coordinate; the weight-derived readout plane), **one quantitative falsifiable
prediction with a fitted R²** (our bathtub analogue: r(b) = f(plane alignment, in-plane angular
fidelity) across 17 bands), causal steering with a differential threshold (partials should flip
at smaller intervention dose than deep nulls), and an honest limitations paragraph that
explicitly scopes OUT circuit-level localization and the training-generation mechanism. Their
accepted paper does exactly this; our evidence already matches or exceeds their granularity, and
our controlled-model experiments cover the generation side they left open. Detailed mapping:
`docs/related_work_draft.md`.

## Why this matters

- **A weak-spot recipe, at its honest strength.** In the two models we probed, the failing set
  follows each model's patch size, and the surviving subset matched the training support we could
  infer from their papers. For a patch-based TSFM with patch length k at sampling interval Δt,
  the risk signals are those completing an integer number of cycles per patch, i.e. periods
  k·Δt/n for integer n (TimesFM at 30-min sampling: 16 h, 8 h, 5.3 h, …). Practitioner
  checklist: if your signal's period is near one of these, benchmark the FM on *your* signal
  before deploying — classical methods may beat it.
- **Benchmark blindness.** Razor-thin failure sets are easy for aggregate evaluation to miss.
  Coverage should be measured on the discretization lattice, not in frequency mass.
- **A worked example of representation-geometry analysis for TSFMs**: where the failure lives
  (readout-side), what it looks like (a shared carrier direction), and where it comes from
  (init-generic seed, trained amplification).

## Planned paper structure (4–7 pages)

1. Intro — the counter-intuitive failure: a trivial copy task that a 200M-parameter model
   trained on O(100B) timepoints gets catastrophically wrong; the rational/irrational
   reframing (interpolation works at the probed off-grid points, breaks at lattice points).
2. The phenomenon — sweep figures, robustness checks, the Bolt cross-check (lattice follows the
   patch), the infectious mixtures (with their partner-specific exceptions reported honestly),
   and the controlled analogue (surviving set flips under diet and patch-size manipulations;
   graded distance-to-support law).
3. The mechanism — degenerate slice → position invariance (attention no-op, FFN-only
   nonlinearity) → trajectory-conditional transport (no shared linear map) → the weight-derived
   readout plane R_b → graded alignment axis → partials vs deep nulls decomposition, with causal
   anchors (re-embedding rescue, knockout, coherent-vs-incoherent perturbation) and the open
   gaps G1–G4 stated honestly.
4. A second axis (controlled, short) — target-function complexity writes the learning schedule,
   representation-side and signal-frequency-invariant (the PM-graft experiments): coverage is not
   the only factor.
5. The origin — training-support inference (diet recipe + controlled-model causality) as the
   generation-side story; scoped per the Shape-of-Addition granularity benchmark.
6. Implications — weak-spot recipe, benchmark blindness, OOD/coverage measurement; the
   conclusion: forecasting behavior is an interaction of architecture, dataset, and learning
   dynamics.

## Repository structure

- `src/horizon/` — the probe harness (`probe.py`, `data.py`, `utils.py`, `model.py`).
- `tests/` — round-trip and metric sanity tests for the harness.
- `experiments/` — numbered, one folder per experiment; every figure is reproducible with one
  command.
- `docs/` — related work, reviewer notes, the paper draft.

## Roadmap (reviewer-driven, pre-submission)

Ordered by leverage; deadline 2026-11-20.

1. **Quantitative error model** (minutes, offline) — fit r(b) = f(cos(P₂₀, R_b), g_resid) over
   17 bands; the bathtub analogue, with an R². Turns the descriptive graded axis into a
   falsifiable prediction (Shape-of-Addition move 5).
2. **Dose-response steering** (minutes, offline) — plane re-embedding at interpolated doses;
   partials must flip at smaller dose than deep nulls (the differential-threshold test).
3. **G1 block-level localization** (minutes, inference) — per-block 2×2 plane-JVP chain over
   stages 0–5 + same-input intervention at the identified block; which early block is the
   rotator.
4. **G2 gate census** (minutes, inference) — SiLU gate pre-activations along the collapsed
   curves, band-selectivity signature (explicit routing vs passive dynamics).
5. **G3 training-side closure** (SimTFM, controlled) — reproduce the routing structure under
   controlled diets (preliminary diet×patch causality already in place).
6. **On-lattice real-data case** (minutes) — resample electricity to 45-min sampling so the
   daily cycle lands at b=1; MASE vs seasonal naive/ETS (R2).
7. **G4 advancement decomposition** (optional) — ψ-parameterization; where the band-specific
   2πb advancement lives (chain vs readout convention).

Full reviewer reports: `docs/reviews/`. Related-work draft: `docs/related_work_draft.md`.
