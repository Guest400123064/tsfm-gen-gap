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

## The mechanism chain

One sentence per link; each is backed by experiments (ported into `experiments/`).

1. **The degenerate slice.** Integer cycles per patch ⇒ every patch is bit-identical ⇒ a
   razor-thin slice of input space where the context carries no drift information.
2. **Sparse support (causally confirmed in a controlled model).** TimesFM's published data
   recipe draws integer periods, so only periods that divide the patch size can produce
   bit-identical patches — which matches the surviving set exactly. A controlled experiment (a
   small transformer, single-tone corpora) confirms the causal claim: the surviving set equals
   diet ∩ divisors(patch) and flips under BOTH manipulations — removing a divisor's period from
   the diet degrades that band, and changing the patch size shifts the surviving set with it.
   Real-world series are never exactly periodic, so they contribute no support either.
3. **Position invariance.** On the slice, the 20-block stack collapses to a single-patch
   function: first- and last-token states are bit-identical at every layer (RoPE rotates only
   queries/keys; attention over identical values is count-invariant).
4. **Readout-side failure.** The tone information survives to the last block (linearly
   recoverable at every layer). The failure is directional: the failing states point along a
   common "carrier" direction (b = 5 and b = 6 align at cos 0.84), the head's band synthesis
   directions barely overlap it (cos ≈ 0.01–0.10), and trained-tone states avoid it at the final
   block.
5. **A tax, not a gate — partially.** Block 20 implements the graded part of the routing as a
   mostly content-blind, proportional "carrier tax" (≈45 % of the norm subtracted along the
   carrier by the FFN, ≈14 % by attention). Trained tones arrive shallow in the carrier and get
   flipped out; nulls arrive deep and stay. The tax is not the whole story — noise is taxed
   harder than tones, so a content-sensitive discriminator remains, and we have not located it
   (it lives in an out-of-plane feature carrying ≈1 % of the variance).
6. **The rock and the carving — at FM scale.** An untrained network shows the same qualitative
   structure (a shared drift direction, monotone norm growth) but a much weaker one; its direction
   is seed-dependent and unrelated to the trained carrier. The carrier's *dominance* and the
   routing are trained. This picture is scale-dependent: in the controlled toy model, training
   REDUCES the shared direction (PC1 share falls 0.153 → 0.122) — specialization, not
   concentration. The amplification of the carrier to dominance is an FM-scale phenomenon, not a
   universal training dynamic.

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
3. The mechanism — degenerate slice → position invariance → readout-side mismatch → carrier tax
   → the geometric boundary (with the keep/collapse discriminator honestly open).
4. A second axis (controlled, short) — target-function complexity writes the learning schedule,
   representation-side and signal-frequency-invariant (the PM-graft experiments): coverage is not
   the only factor.
5. The origin — rock vs carving at FM scale, with the toy-scale reversal (training specializes,
   not concentrates) reported honestly as a scale gap.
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
4. **Controlled SimTFM diet × patch experiment** — **DONE (preliminary)**: surviving set =
   diet ∩ divisors(patch) under both manipulations; graded distance-to-support law; carrier
   dominance does NOT emerge at toy scale (scale gap documented).
5. **Claim reframing** (writing) — three-class taxonomy (survivors/partials/nulls), finite-width
   nulls, noise-robustness as the practitioner hook, the recipe restated as `k·Δt/n` with a
   physical-unit lookup table, demote the tax to "explains the graded part" with the keep/collapse
   discriminator as an open out-of-plane question.

Full reviewer reports: `docs/reviews/`. Related-work draft: `docs/related_work_draft.md`.
