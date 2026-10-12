# The Patch Grid Is Not Neutral

Annoyingly simple failure modes of time-series foundation models.

**Status**: working paper — target: AI4TS workshop @ AAAI-27 (submissions due 2026-11-20;
4–7 pages + optional appendix, double-blind). This repository is kept anonymous during review.

## The claim

Pretrained time-series foundation models (TSFMs) generalize smoothly across the continuum of
input frequencies — except on a razor-thin lattice aligned with their own patch grid, where they
fail catastrophically on inputs that a one-line baseline (repeat the last patch) solves perfectly.
This is **at least one failure mode — a surprisingly simple one**, tightly coupled to the
patch-based architecture shared by modern TSFMs. The lesson is broader than the failure itself:
the representation space induced by patching is **not as dense as is commonly assumed** — its
coverage has lattice-shaped holes, and interpolation across them breaks. A second, orthogonal
factor compounds the picture: **target-function complexity can disagree with performance even
where coverage is dense**. The prediction mechanism of a forecasting network is therefore an
interaction of architecture, dataset, and learning dynamics — and coverage should be scrutinized
on the discretization lattice, not in frequency mass.

## The phenomenon in one table

TimesFM 2.5 (patch 32), pure tones at `b` cycles per 32-sample patch, context 512, horizon 32,
unit power, median forecast. `r` = per-band energy retention (1 = perfect continuation).

| b      | 4.0  | 5.0  | 5.3  | 6.0   | 8.0  |
|--------|------|------|------|-------|------|
| r      | 1.01 | 0.14 | 0.99 | 0.006 | 1.00 |

- **Razor-thin nulls**: r(6.0) = 0.006, but r(5.9) = 0.60 and r(6.1) = 0.61 (half-width
  0.02–0.06 band units).
- **The surviving set = the patch divisors**: TimesFM keeps {1, 2, 4, 8}; Chronos-Bolt
  (patch 16) keeps {2, 4, 8} and drops 1 — each model's lattice follows **its own patch size**.
- **The failure is a misrouting, not a blanking**: the forecast keeps ~half the energy at the
  WRONG frequency (5.0 locks to 5.33 + 4.58); at 6.0 the output is bistable (phase-dependent
  branch selection).
- **Mixtures fail nonlinearly**: bands are orthogonal in function space and patch-local, yet any
  null-band power drags the trained bands down, graded by the null's share (25% share → 96%
  retention; 50% → 32%).
- **The failing set is measure-zero**: benchmarks sample the continuum and hit it with
  probability zero; persistence beats a 200M-parameter model on it.

## The mechanism chain

One sentence per link; each is backed by experiments (ported into `experiments/`).

1. **The degenerate slice.** Integer cycles per patch ⇒ every patch is bit-identical ⇒ a
   measure-zero slice of input space where the context carries no drift information.
2. **Sparse support.** Training touches this slice only at {1, 2, 4, 8} + constant content:
   integer-period synthetic generators can align to the patch only when the period divides it;
   real data is never exactly periodic. Everything else on the slice has zero loss share.
3. **Position invariance.** On the slice, the 20-block stack collapses to a single-patch
   function: first- and last-token states are bit-identical at every layer (RoPE rotates only
   queries/keys; attention over identical values is count-invariant).
4. **Readout-side failure.** The tone information survives to the last block (linearly
   recoverable at every layer). The failure is directional: the block-20 state points along a
   shared "carrier" direction ~90° from every trained tone direction, and the head's band
   synthesis directions are ~orthogonal to it.
5. **A tax, not a gate.** Block 20 implements the routing as a mostly content-blind,
   proportional "carrier tax" (~45% of the norm subtracted along the carrier by the FFN, ~14%
   by attention). Trained tones arrive shallow in the carrier and get flipped out; nulls arrive
   deep and stay. The apparent decision boundary is **geometric** — it emerges from upstream
   placement × a flat tax, not from a trained classifier.
6. **The rock and the carving.** The carrier's *existence* is initialization-generic (untrained
   nets have a shared drift direction), but its *dominance* (94% PC1 share) and the routing are
   trained. Training performs one large rescale of a generic axis plus a thin content-specific
   carving.

## Why this matters

- **A public weak-spot recipe.** For any patch-based TSFM: the singular set is the signals whose
  period divides the patch size; the surviving subset is the training support on that set
  (readable from the training-data section of the model's paper); everything else is a pole.
  Practitioner checklist: if your signal's period divides the patch and its content was never in
  training, benchmark the FM on *your* signal before deploying — classical methods will likely
  beat it.
- **Benchmark blindness.** Measure-zero failure sets are invisible to aggregate evaluation.
  Coverage should be measured on the discretization lattice, not in frequency mass.
- **A worked example of representation-geometry analysis for TSFMs**: where the failure lives
  (readout-side), what it looks like (a shared carrier direction), and where it comes from
  (init-generic seed, trained amplification).

## Planned paper structure (4–7 pages)

1. Intro — the claim; the rational/irrational reframing: the model is smooth on the continuum
   but has razor-thin failures on the patch lattice, a few of which training has filled in —
   **at least one failure mode, surprisingly simple**; coverage/interpolation as the framing.
2. The phenomenon — sweep figures, robustness checks, the Bolt cross-check (lattice follows the
   patch), the infectious mixtures.
3. The mechanism — degenerate slice → position invariance → readout-side mismatch → carrier tax
   → the geometric boundary (with the keep/collapse discriminator honestly open).
4. A second axis (controlled, short) — target-function complexity writes the learning schedule,
   representation-side and signal-frequency-invariant (the PM-graft experiments): coverage is not
   the only factor.
5. The origin — rock vs carving (untrained-network comparison, honestly framed as an endpoint
   comparison).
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

1. **Causal block-20 intervention** (minutes, inference) — zero the carrier subtraction; does the
   readout recover? Upgrades the "carrier tax" from decomposition to mechanism (R1/R3).
2. **Detuning × noise basin in physical units** (minutes, inference) — the null's basin boundary
   under injected noise; R2's decisive experiment, also serving R1's manipulation demand.
3. **On-lattice real-data case** (minutes) — resample the electricity corpus to 45-min sampling so
   the daily cycle lands at b=1; report MASE vs seasonal naive/ETS (R2).
4. **Controlled SimTFM diet × patch experiment** (the one training run) — the causal anchor for
   "training support → surviving set" (R1 critical, R3).
5. **Claim reframing** (writing) — three-class taxonomy (survivors/partials/poles), finite-width
   nulls instead of "measure-zero poles", noise-robustness as the practitioner hook, the recipe
   restated as `k/P ∈ ℤ` with a physical-unit lookup table, drop "rescale" from the init claim,
   demote the tax to "explains the graded part" with the keep/collapse discriminator as an open
   out-of-plane question.

Full reviewer reports: `docs/reviews/`. Related-work draft: `docs/related_work_draft.md`.
