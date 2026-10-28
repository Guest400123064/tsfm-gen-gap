# PLAN — Time Series Foundation Models Generalize with Holes

**Status**: experiment design for the AI4TS @ AAAI-27 workshop paper (due 2026-11-20;
4–7 pages + appendix, double-blind). This document replaces the earlier broad
frequency-bias programme for the paper; the lab journal and the FM-side raw results remain in
`../tsfm-freq-bias/experiments/`.

---

## 0. The one question

> When a time-series foundation model fails on a trivially simple pure-tone continuation, is
> the failure explained by memorization (a lookup table over training patterns), or by a
> rule-like mechanism whose input→readout mapping is not pinned?

The paper answers: **not a lookup table**. The model learns a 2-D phase ring and a per-patch
phase-advancement operation; the failure is downstream, in the token→readout transport/gain.
The ultimate cause of the unpinned mapping is still open; the paper tests candidate causes
causally in a controlled model rather than asserting a data-side story.

**Explicit non-claim.** We do not use a distance-based novelty metric. No such metric is
claimed to explain the failure. The causal evidence is interventional: diet, head, depth,
capacity, and activation interventions in the toy.

---

## 1. What is established, and what is not

### Established (with existing evidence)

1. **The phenomenon is real and selective.** TimesFM 2.5 fails at integer cycles/patch
   (b=5,6: r 0.14, 0.006) while off-grid neighbours work (b=5.3: r 0.99). The surviving set is
   the dyadic patch-divisor set; the failure is razor-thin.
2. **The representation is rule-like.** Every band's 16-phase family is a 2-D ring at the
   tokenizer and through the stack; the head reads a rank-2 plane `R_b` per band, recoverable
   from weights; the ring survives in working and failing bands.
3. **The transport is trajectory-conditional.** Each working band has its own linear
   isomorphism `J_b`; there is no shared linear map across bands. For degenerate integer-b
   content, attention is a mathematical no-op and the FFN gate is the only nonlinearity.
4. **The failure is located by geometry.** `r ≈ 1.38·cos(P₂₀, R_b) + 0.05·g`, `R² = 0.891`
   across 17 TimesFM bands; the toy gives `r ≈ 1.36·cos`, `R² = 0.958`.
5. **Causal anchors in the FM.** Re-embedding the ring onto `R_b` rescues (0.13 → 0.44–0.49);
   plane knockout kills a working band (1.02 → 0.005); a deterministic phase advance rescues a
   null (0.13 → 0.67); white noise does not.
6. **Diet causality in the toy.** A local drifting diet pins the degenerate fixed point
   (r ≈ 0.94–0.95) in a converged small model; sparse integer-only diets leave it unpinned.
7. **Cross-architecture replication (appendix).** Chronos-Bolt and Timestral also carry 2-D
   phase rings at working and failing bands. Timestral's failure is a decoder-token phase-gain
   collapse (retention vs log ring-radius/total-norm, Pearson +0.928 at 209M).

### Not established

- The **ultimate cause** of the unpinned mapping. Candidate causes: data diet, optimization,
  capacity, head nonlinearity, depth, patch size, normalization. The paper does not choose one
  without a controlled test.
- A validated **distance/novelty metric**. We deliberately do not introduce one.
- The **razor in the toy**. The current linear head tolerates broken rings; the nonlinear-head
  experiment is the missing causal link.
- The FM's **training distribution**. Data-side statements about the FM are inferences; the
  causal evidence is in the toy.
- **Generality across all TSFMs**. The census is a replication, not a universal law.

---

## 2. Hypotheses and alternatives

| ID | Hypothesis | What would support it | What would falsify it |
|---|---|---|---|
| H1 | The model learns a shared rule (ring + rotation + advancement), not a lookup table. | Ring at every band; linear angle map; off-grid continuation; held-out toy frequencies work. | Failing bands lack rings; performance tracks training-pattern identity only. |
| H2 | The failure is downstream of the ring, in the token→readout mapping/gain. | Ring survives failing bands; alignment/gain predicts retention; re-embedding rescues. | Ring itself deforms before the readout in most failures. |
| H3 | The data diet can pin/unpin the mapping. | Diet flips alignment and retention in the toy; local drifting diet pins the fixed point. | Diet changes do not move alignment/retention. |
| H4 | Capacity/optimization, not diet, explains the holes. | Underfit/overfit controls; depth/width sweeps; convergence checks. | A converged model with the same diet still fails. |
| H5 | The head nonlinearity amplifies a small mapping error into a razor. | Linear vs SiLU head ablation; SiLU reproduces the razor. | Both heads behave the same. |
| H6 | Patch size / architecture sets the failure lattice. | Patch-size sweep in the toy; cross-model lattice follows patch size. | Failure lattice is invariant to patch size. |

These are not mutually exclusive. The paper's job is to separate them, not to declare one.

---

## 3. Experimental principles

1. **Toy causal first, FM descriptive second.** Every causal claim must come from a controlled
   manipulation; FM results motivate and replicate, they do not establish causation.
2. **One variable at a time.** Diet, head, depth, width, patch size, and advancement are
   separate knobs. No confounded sweeps.
3. **Same metrics everywhere.** `r`, `k̂`, `Δk`; ring top-2 share, s1/s2, angle coherence;
   readout-plane alignment; transport residual. The toy and FM use the same code path where
   possible.
4. **Convergence is a precondition.** Report variance explained / train loss; do not interpret
   an underfit model's failure as a mechanism.
5. **No distance-based novelty metric.** Do not add one post hoc. If one is ever introduced, it
   must be validated independently before it appears in a claim.
6. **Negative results are results.** If the nonlinear-head toy does not reproduce the razor,
   report it and narrow the claim.

---

## 4. Experiment contracts

### E0 — Harness rewrite (week 1)

Files: `src/gap/data.py`, `model.py`, `probe.py`, `utils.py`; `tests/`.

- `data.py`: pure tone `(b, φ, A, k, n)`; per-patch advancement `Δφ`; diet sampler over
  `(b, Δφ, A)`; mixture/noise only if needed; deterministic seeds.
- `model.py`: toy SimTFM (patch 32, context 512, configurable depth 1–4, hidden 128–256,
  4 heads, SiLU MLP, **configurable head: linear vs residual SiLU**); checkpoint save/load.
- `probe.py`: retention, complex amplitude, ring census, readout plane inversion, transport
  fit, intervention hooks.
- `utils.py`: SVD/plane metrics, checkpoint I/O, plotting.
- Tests: tone round-trip, retention edge cases, ring on synthetic circle, readout plane on a
  synthetic rank-2 head, diet determinism, model forward shapes.

**Exit criterion**: `pytest` green; a toy trained on a dense drifting diet reaches
var_expl > 0.99; the new harness reproduces the P31 alignment law within noise.

### E1 — Phenomenon census (FM; week 2)

Models: TimesFM 2.5, Chronos-Bolt, Timestral 209M (5M size control), Toto, TimeFM/Moirai if
available. Probe integer bands 1–16 + off-grid neighbours, 16 phases, native context where
possible, horizon 32.

Report per model: patch size, `r(b)`, surviving set, failure width, ring presence. This is a
replication table, not a causal claim. Expected: a competent TSFM predicts a pure tone
near-perfectly everywhere; failures follow the model's own patch lattice / recipe.

**Status**: done for TimesFM 2.5 (ctx 512), Chronos-Bolt (ctx 512), and Timestral-209M
(ctx 8192), integer bands 1–15, 16 phases. Outputs in `experiments/0_tsfm_failures/`.
Toto/TimeFM skipped for environment reasons.

### E2 — Representation (FM + toy; week 2)

- Ring census: tokenizer + every block; top-2 share, s1/s2, angle coherence, radius, centre.
- Readout plane `R_b`: weight-only inversion; smoothness over frequency.
- Transport `J_b`: per-band fit; leave-one-band-out; attention no-op check for integer b.
- Toy: same metrics; compare ring/readout/transport to the FM.

**Exit criterion**: the ring/readout/transport story is reproduced in the new harness; no
metric depends on the old ad-hoc scripts.

### E3 — Generalization to off-grid / held-out frequencies (week 2)

- FM: off-grid bands (5.1, 5.3, 5.5, 6.5, 10.3, 14.5), retention and advancement accuracy.
- Toy: train on a diet that excludes a target frequency; test on it; compare to a diet that
  includes it.
- **This is the direct test of “lookup table vs rule”**: a lookup table should fail between
  training points; a rule should continue off-grid.

### E4 — Failure locus (week 2–3)

- Alignment/gain vs retention: FM `cos(P₂₀, R_b)`; Timestral decoder-token gain; toy alignment.
- Ring vs mapping: for each failing band, is the ring clean and the mapping wrong, or is the
  ring itself deformed? Report both axes.
- Interventions: re-embedding, plane knockout, phase advance, noise; toy equivalents.

### E5 — Toy causal suite (week 3; main experiments)

1. **Diet**: integer-only vs dense drifting vs mixed; measure ring, alignment, retention.
2. **Advancement**: train with `Δφ=0` only, `Δφ≠0` only, mixed; test the degenerate slice.
3. **Head**: linear vs residual SiLU; does the razor appear?
4. **Depth/width**: 1–4 layers, 128–256 hidden; is the failure a capacity artifact?
5. **Patch size**: 16 vs 32; does the surviving set follow the patch lattice?
6. **Interventions**: re-embedding / knockout / phase advance in the toy.
7. **Positive control**: a diet that explicitly covers the degenerate slice at the failing
   frequency. If a converged model still fails, the data-side hypothesis is rejected.
8. **Crossed controls**: diet × capacity (2×2) and diet × head (2×2), both converged, to
   separate H3 (data) from H4 (capacity) and H5 (head nonlinearity).

Each experiment: 2–3 seeds, convergence check, same metrics, report negative results.

### E6 — Learning dynamics (optional, week 3–4)

Checkpoint every 250 steps; measure ringness, angle linearity, readout alignment, retention.
Question: does the rule form before the mapping? If the ring emerges early and alignment later,
that supports “learned rule, not lookup”. If the ring is present at init, the claim weakens.

### E7 — Writing and figures (week 4)

- Main figures: phenomenon; ring at working vs failing band; alignment law; toy diet causal
  flip; head ablation.
- Appendix: cross-model census, Timestral gain, implementation details, negative results.

---

## 5. Paper outline (4–7 pages)

1. **Introduction** — the puzzle; the memorization reading; the answer; contributions.
2. **The probe** — pure-tone next-patch prediction; metrics; models.
3. **The failure is selective** — lattice razor vs off-grid; not generic OOD.
4. **The rule** — ring, readout plane, phase advancement; evidence against lookup.
5. **The hole** — ring survives; transport/gain fails; toy diet causality; interventions.
6. **What kind of generalization?** — rule-like but not uniform; alternative explanations;
   implications for evaluation.
7. **Limitations** — no distance metric; FM data unobserved; toy scale; pure tones.

Appendix: cross-architecture census, Timestral gain, implementation, negative results.

---

## 6. What we will not claim

- No distance-based novelty metric.
- No “the FM's training data caused this” without the toy intervention.
- No circuit-level localization.
- No universal law across all TSFMs; the census is a replication.
- No claim that the model generalizes uniformly; the holes are part of the result.
- No real-data intervention in this paper; the blog/lab covers that separately.

---

## 7. Timeline (4 weeks)

| Week | Work |
|---|---|
| 1 | E0 harness rewrite + tests; reproduce P31 alignment law |
| 2 | E1 census, E2 representation, E3 off-grid |
| 3 | E5 toy causal suite; E4 failure locus; E6 if time |
| 4 | E7 writing, figures, appendix, anonymous release |

---

## 8. Naming

- Repository: `tsfm-gen-gap`
- Python package: `gap`
- Paper title: *Time Series Foundation Models Generalize with Holes*
- Anonymous commit identity for the paper repo: `tsfm-gen-gap <anonymous@example.invalid>`
