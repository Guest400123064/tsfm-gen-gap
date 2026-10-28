# Time Series Foundation Models Generalize with Holes

A pure-tone probe of memorization, representation, and the token→readout mapping.

**Status**: working paper — target: AI4TS workshop @ AAAI-27 (submissions due 2026-11-20;
4–7 pages + optional appendix, double-blind). This repository is kept anonymous during review.

## The question

Do time-series foundation models fail on a pure tone because they have memorized training
patterns rather than learned a rule that generalizes?

The probe is the simplest forecasting task there is: continue a pure tone. A competent
forecaster should be near-perfect everywhere on this input. TimesFM 2.5 instead has
razor-thin catastrophic failures at integer cycles per patch, while a tone 0.3 cycles/patch
away is forecast almost perfectly. That pattern is easy to read as memorization: the model
works near training patterns and fails elsewhere.

## The short answer

**No — not in the lookup-table sense.** The model learns a rule-like representation: every
band's phase family is a 2-D ring, the head reads a rank-2 plane per band, and off-grid tones
are continued by a phase-advancement operation. The failure is downstream of the ring, in the
token→readout transport: for some bands the ring is present and the phase is coherent, but the
mapping or its gain is wrong.

Two cautions:

- This is not a claim that the model generalizes uniformly. It generalizes along trajectories
  it represents well and fails where the mapping is not pinned.
- We do **not** claim a distance-based novelty metric. The data-side explanation is a
  hypothesis; the causal evidence comes from controlled diet and intervention experiments in
  the toy model, not from a similarity measure.

## What we observe

| b (cycles / 32 samples) | 4.0 | 5.0 | 5.3 | 6.0 | 8.0 |
|---|---|---|---|---|---|
| retention `r` | 1.01 | 0.14 | 0.99 | 0.006 | 1.00 |

TimesFM 2.5 (patch 32), context 512, horizon 32, median forecast. `r` = per-band energy
retention (1 = perfect continuation).

- **Razor-thin nulls.** `r(6.0)=0.006` but `r(5.9)=0.60`; the failure is 0.02–0.06 band units
  wide. The surviving set is the dyadic patch-divisor set `{1,2,4,8,16}`.
- **The failure is a misrouting, not a blanking.** At b=5 the forecast keeps roughly half the
  energy at the wrong frequency; at b=6 the output is phase-bistable.
- **It is not generic OOD.** Off-grid tones (5.3, 5.5, …) are forecast well. The failure is
  specific to the degenerate integer-cycle slice.
- **Benchmark blindness.** The failure occupies razor-thin bands, so aggregate evaluation can
  miss it entirely; persistence beats the 200M model there.

## The probe

A pure tone is parameterized by band `b` (cycles per 32 samples), phase `φ`, amplitude `A`,
and the per-patch phase advance `Δφ = 2πb (mod 2π)`. Integer `b` means `Δφ = 0`: the next
patch is a copy of the current one. We probe 16 phases per band, context 512 (or the model's
native context in the appendix), horizon 32. Metrics:

- `r` — band-energy retention (phase-blind);
- `k̂` — complex amplitude ratio (phase-aligned);
- `Δk = |k̂ − 1|` — phase error included.

## The representation

- **A 2-D ring per band.** For every band, the 16-phase family traces a circle in a 2-D plane
  of the residual stream — at the tokenizer and after every block. The centred ring survives;
  the origin-based “carrier collapse” of earlier drafts was a measurement artifact. What grows
  mid-stack is a common offset, which the last block partly re-centres.
- **A rank-2 readout plane per band.** The head is a pointwise residual MLP
  (`out(silu(hidden(h))) + residual(h)`, no bias). In the small-signal regime the band-b
  energy is `¼ hᵀQ_b h` with `Q_b = (MW)ᵀB(MW)`, exactly rank 2.
  Its top eigenspace `R_b` is the plane the head reads; it is recoverable from the head weights
  alone. `R_b` varies smoothly over frequency — the lattice structure is not in the readout.
- **A trajectory-conditional transport.** Each working band's tokenizer ring is mapped onto
  `R_b` by its own linear isomorphism `J_b`, but there is no shared linear map — not even among
  working bands. For degenerate integer-b content, attention mixing is a mathematical no-op
  (identical patches); the only nonlinearity is the FFN gate. For drifting content, attention
  participates.
- **The task's intrinsic geometry.** A pure-tone forecast is a circle map `S¹ → S¹`; the
  minimal faithful representation of a circle under a linear readout is 2-D. The ring is the
  network's minimal model of that topology. This is a task-derived argument, not a theorem
  about SGD.

## Where it breaks

- **A quantitative alignment law.** Across 17 TimesFM bands, `r ≈ 1.38·cos(P₂₀, R_b) + 0.05·g`,
  `R² = 0.891`; the controlled model gives `r ≈ 1.36·cos`, `R² = 0.958`. The geometry locates
  the failure, it is not merely correlated with it.
- **The ring is not the failure.** Working and failing bands both have rings; the difference is
  whether the transport lands the ring on `R_b`. The deepest nulls additionally distort the
  in-plane angular map, but that is a secondary axis.
- **The failure axes are graded.** Plane routing (partials such as b=5/9/12/13), in-plane map
  distortion (deep nulls), and amplitude calibration (b=12) are different ways the same
  downstream mapping can fail. A fourth candidate axis measured out as a basis artifact.
- **The model's own degenerate state is special.** At an unsupported integer, the fixed-point
  state sits off the smooth drifting arc (a representational cusp), yet the head can still read
  it; the failure is what the model's own trajectory produces, not a missing representation.
  At a supported integer (b=4), the state follows the smooth drifting arc.

## Causal anchors (TimesFM)

- **Re-embedding the ring onto `R_b`** at any stage ≥ 1 rescues the readout: `r 0.13 → 0.44–0.49`;
  the tokenizer stage cannot be re-pointed, so the early blocks must do the rotation.
- **Knockout** of a working band's plane alignment kills it: `1.02 → 0.005`.
- **A deterministic per-patch phase advance** rescues a null (`0.13 → 0.67`, peaked at
  `π/8–π/4` rad/patch). White noise at any SNR below dominance does nothing; at dominant SNR it
  only destroys the tone. The failure is specific to coherently degenerate history.
- **Dose–response**: the rescue threshold is graded with null depth; b=11 never flips, so plane
  rotation alone cannot fix multi-component failures.

## The controlled model

The toy is the causal workhorse; the FM analysis is reverse-engineering.

- A minimal patch transformer (patch 32, context 512, 2–3 layers, SiLU MLP, configurable head)
  trained on controlled pure-tone diets.
- **Diet manipulations** flip the failure: a local drifting support pins the degenerate fixed
  point (r ≈ 0.94–0.95) in a fully converged model; sparse integer-only diets leave it
  unpinned. The earlier one-layer failures were capacity/underfit artifacts.
- **The head nonlinearity** is configurable: the default is a residual SiLU head
  (`out(silu(hidden(h))) + residual(h)`), matching the FM output block; `linear` is the
  ablation. The open question is whether the nonlinear head reproduces the razor; if it does
  not, that is a reported limitation, not a hidden assumption.
- **Alternative explanations are tested, not assumed.** Data diet, capacity/optimization,
  head nonlinearity, depth, and patch size are separate knobs in the toy. The paper does not
  claim a data-side cause until those knobs separate it from the alternatives.

## Cross-model census (appendix)

The main claims stay on TimesFM + the controlled model. The appendix checks whether the
phenomenon and the ring are model-specific.

- **Chronos-Bolt** (patch 16, T5 encoder-decoder): the centred phase family is a clean 2-D ring
  at every band, working and failing (top-2 variance 0.946–0.981, s1/s2 1.01–1.12, angle
  coherence 0.999–1.000). Encoder-side only.
- **Timestral** (Mistral; patch 32; 209M, 24 blocks): the forecast-query (decoder) token is a
  clean 2-D ring at every band; the late context token develops a large common offset. The
  failure axis is phase **gain** — across integer bands, retention vs
  `log(ring_radius / total_norm)` at decoder block 22 has Pearson **+0.928** (angle coherence
  +0.465). The 5M model has a flatter profile and a weak gain axis.
- **Toto / TimeFM / other open checkpoints**: census in progress. The expectation is that a
  competent TSFM predicts a pure tone near-perfectly everywhere; any failure should follow the
  model's own patch lattice / training recipe, not a universal frequency law.

## Scope and limitations

- We study pure tones, not real-world series; the probe is deliberately minimal, not a
  benchmark claim.
- The FM training distribution is unobserved. Statements about the data side are inferences;
  the causal evidence is in the controlled model.
- The toy is small and does not yet reproduce the razor with a nonlinear head. The paper will
  state which claims are established in the toy and which are FM-side observations.
- We do not claim circuit-level localization, a formal memorization test, or a distance-based
  novelty metric.
- The blog-side frequency-bias synthesis lives in the parent project (`tsfm-freq-bias`); this
  repository is the workshop paper.

## Repository layout

- `README.md` — the paper skeleton (this document).
- `.agents/PLAN.md` — the experiment design: contracts, controls, priorities.
- `docs/README.md` — document inventory and status.
- `docs/related_work_draft.md` — related-work survey.
- `docs/interp_tools_review.md` — interpretability-tooling review.
- `src/gap/` — the probe harness (`data.py`, `model.py`, `probe.py`, `utils.py`).
- `experiments/` — numbered, one folder per experiment; figures reproducible with one command.

## Roadmap (pre-submission, deadline 2026-11-20)

1. **Harness rewrite** — **core done**: `data.py`, `model.py`, `probe.py`, `utils.py`, and
   tests. Still to add: the diet sampler and the ring/readout/transport probes.
2. **Toy causal suite** — diet, per-patch advancement, nonlinear head, depth/capacity, causal
   interventions. This is the main experiment set.
3. **Cross-model census** — **done for TimesFM, Chronos-Bolt, Timestral**; same probe, same
   metrics (`experiments/0_tsfm_failures/`). Toto/TimeFM skipped for environment reasons.
4. **FM replication** — alignment law and causal anchors on TimesFM; re-run the key numbers
   through the new harness.
5. **Learning dynamics (optional)** — ring emergence and transport alignment over training;
   strengthens “learned rule” vs “lookup”.
6. **Writing** — sections 1–7; limitations and appendix.
