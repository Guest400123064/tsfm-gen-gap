# PLAN — Time Series Foundation Models Struggle on Circle Maps

**Status**: experiment design and execution plan for the 4-page AI4TS @ AAAI-27 workshop
paper (4 pages + optional appendix; double-blind). This document replaces the earlier
"Generalize with Holes" plan. The lab journal and the raw FM runs remain in
`../tsfm-freq-bias/experiments/`; this repository is the paper.

---

## 0. Thesis and narrative

> **TSFMs learn useful low-dimensional phase geometry, but not a stable
> context-conditioned rotation family.** The current phase is decodable; the phase
> advance is only partially decodable; the `Δ → next 32 samples` map does not generalize
> across frequencies. Competence covers a small island of an elementary function class,
> while aggregate benchmarks such as GIFT-Eval remain high.

**Formalization (use this, not "circle map" without qualification).** Let `x_j ∈ R^k`,
`k=32`, be the `j`-th input patch. For a pure tone,
`x_j(τ)=A cos(2πbτ/k+φ_j)`, `φ_j=φ_0+jΔ`. We evaluate the next `h=32` samples
`x_{T+1}[0:h]`, not one scalar. In phasor coordinates, the phase at the start of the
target window is `z_{T+1}=e^{iΔ}z_T`. The basic **continuation** case is
`Δ=2πb (mod 2π)`; the general family allows `Δ` independent of `b`. This is a
**context-conditioned rotation family** on a 2-D phasor with an `h`-sample waveform
readout. "Circle map" is the phase-only reduction and is used as shorthand in the title.

**Horizon convention.** `h=32` is one TimesFM input-patch length. It is not TimesFM's
native output patch: TimesFM 2.5 predicts a 128-step output patch (4 input patches), so
the target is the first quarter of that output. Chronos-Bolt uses input patch 16 and a
64-step output; Timestral uses input patch 32 and a 1,024-step output. Say "next 32
samples", not "next patch", unless the model's native output patch is named.

**Narrative order.**

1. Formalize the family and ask whether TSFMs learn it.
2. Start from pure-tone continuation; show catastrophic failure; then show that working
   bands are not safe either (`b=4` fails under a non-trivial per-patch advance). Admit
   the OOD caveat, but argue that a foundation model with sufficient context should learn
   the simplest induction; a small transformer trained on the task should too.
3. Anatomy: analyzer/tokenizer → context aggregation + routing/transport → readout head.
   Cite TimesFM, Chronos, and efficient forecasters such as TinyCast and Reverso. Focus
   on TimesFM 2.5 (standard architecture; next-output-patch training, input patch 32,
   output patch 128; our 32-sample target is the first quarter).
4. Probing: are the sufficient statistics decodable? Phase is; Δ is partial; the target
   map does not generalize across held-out advances. The collapse is not purely
   informational, but representation alone is not sufficient.
5. Wrap-up: the generalization gap not seen in aggregate evaluation; open questions
   (no circuits, no cause of distortion/misalignment); no complete theory.

**Toy-model slot (appendix).** Train `SimTFM` on next-patch prediction over this family
and test held-out frequencies/advances; the sparse-diet toy already reproduces the
"ring present, readout fails" pattern. The full grid is appendix material.

The paper is a **diagnosis**, not a fix. The earlier plan tried to locate and repair a
frequency-specific bug. The current evidence says the gap is broader and more structural:
the model can learn a reasonable manifold/phase code, but the internal mapping from
context to the next phasor is not a stable function of frequency and advance.

Three consequences:

1. **Do not conflate geometry and map.** A clean ring is neither necessary nor sufficient
   for a good forecast; distortion and readout misalignment are separate axes.
2. **Do not conflate local interpolation with generalization.** The model can work on seen
   bands/advances while failing on held-out frequencies.
3. **Do not use aggregate benchmark scores as evidence of a learned rule.** The failure is
   a structured subset of the function class, not a generic difficulty ordering; the
   pretraining measure is unobserved.

**Explicit non-claim.** We do not propose a repair, a distance-based novelty metric, or a
full circuit-level mechanism. The contribution is the gap and its measurement.

---

## 1. Claims and evidence status

| # | Claim | Evidence | Status | Paper slot |
|---|---|---|---|---|
| C0 | The object is a context-conditioned rotation family, not a circle map; target is the next 32 samples (`h=32`), continuation is the basic case | formalization in §0; `Δ=2πb` continuation, independent `Δ` in general | done (conceptual) | §1 |
| C1 | Pure-tone failure is selective and non-monotone; not explained by rectangular-window leakage | E0 census: TimesFM fails at b=5,6,7,9,10,11,13,14,15 but works at b=4,8 and off-grid 5.3/10.3; pretraining measure unobserved | done | Fig. 1 |
| C2 | The model learns a low-dimensional phase code, but not all rings are clean | E1: tokenizer harmonic R² median 0.996; last-layer median 0.959, min -1.033; b7 0.252 vs b8 0.995 | done | Fig. 2 |
| C3 | Distortion and readout misalignment are separable axes | E1/E4: harmonic R² / angular residual vs P20–R_b principal angles and energy in R_b | done | Fig. 2/3 |
| C4 | Token→last mapping is band-specific; no shared linear transport | E1 per-band 2×2 fits; LOBO far worse than in-sample | done (old LOBO number to be re-checked) | Fig. 2 |
| C5 | Phase is decodable; Δ is weak at some bands; target map is not recovered at b5/b5.3 by this probe | E8: phase R²≈1; Δ cosine 0.62–0.80 (b5.3 0.420 vs constant 0.387); target R² b5 -0.106, b5.3 -0.221; positive at b4/b8 | done | Fig. 3/Table 1 |
| C6 | Advance response is band-specific and non-monotonic | E2 broad sweep 31 bands ×12 advances; preferred Δ varies by band; working bands also fragile | done | Fig. 1 (§1) |
| C6b | Working bands are not safe under a controlled phase advance | E2 maintained: b4 1.017 → 0.663 at Δ=π/3; b8 0.997 → 0.265 at Δ=2π/3 | done | Fig. 1 (§1) |
| C7 | Preserved code is ~4D while head readout is rank-2 | E3 capacity control: PCA2 enough on working bands; PCA4 >0.94 on failures; head small-signal rank 2 | done | Fig. 3/appendix |
| C8 | Sparse frequency diet reproduces ring-present/readout-fail | E7: train {4,8}; b5/6/7 r≈0.004–0.009, ring R² 0.85–0.96; window α no rescue | done | Table 1/appendix |
| C9 | Transport alone is not the failure | E6: DFT-input fixed-analysis/synthesis model solves copy at all α | done (null result) | appendix |
| C10 | The phenomenon replicates across model families | E0: Chronos-Bolt, Timestral-209M census | done | appendix |
| C15 | Analyzer → context/routing → readout is a shared structure | TimesFM, Chronos, TinyCast, Reverso | done (literature) | §2 |
| C16 | TimesFM 2.5 is a standard patched decoder trained on next-output-patch prediction; input patch 32, output patch 128 | model card + code: 20 layers, d=1280, context 16,384; trained on next 128 steps, 4 input patches per output | done | §2 |
| C17 | Decoded sufficient statistics can drive a predictor | E10: probe Δk 0.414/0.730/0.409/0.665 vs model 0.345/0.405/0.912/0.534; `r=1` by construction | first run inconclusive | appendix negative result |
| C11 | The sufficient-statistics conclusion survives the deployed revin path | U1 | **TODO** | Fig. 3 robustness |
| C12 | Probe/toy patterns survive multiple seeds | U2 | **TODO** | appendix |
| C13 | Cross-model sufficient-statistics probe | U4 | **TODO** | appendix |
| C14 | Two-patch minimal map | E9 | exploratory; **not in paper** | — |

### Section ↔ experiment map

| Paper section | Group | Sub-experiments |
|---|---|---|
| §1 Function class and the failure | `experiments/0_failure` | E0 census, E2 advance sweep |
| §2 Anatomy | `experiments/1_anatomy` | E1 geometry, E4 readout/many-to-one |
| §3 Probing | `experiments/2_probing` | E3 capacity/landmark, E8 sufficient statistics |
| §4 Discussion | — | no new experiments |
| Appendix | `experiments/2_probing`, `experiments/3_appendix` | E10 predictor (negative), E5 spectral, E6 DFT, E7 toy, E11 aliasing; E9 archived/out |

---

## 2. Experimental principles

1. **TimesFM main, cross-model appendix.** The 4-page paper does not claim universality
   across all TSFMs; E0 is a replication table, not a law.
2. **Same metrics everywhere.** `r`, `khat`, `Δk`; harmonic R², top-2 share, phase
   coherence; principal angles, energy in `R_b`, PCA-k probe. No ad-hoc metric.
3. **Separate the axes.** Report in-plane distortion and readout misalignment separately;
   do not use "the ring exists" as evidence of success.
4. **Respect the deployed path.** The FM probe must be replicated with internal revin
   before the sufficient-statistics claim is final.
5. **Convergence and seeds.** Toy claims require converged runs and ≥2 seeds; probes
   report seed variability.
6. **No fixing language.** PM, re-embedding, and window interventions are probes, not
   proposed repairs.
7. **Negative results are results.** E6 is a null result; report it.

### 2.1 Gaps from the literature/probing audit (refactor backlog)

These are not new experiments yet; they are the controls to add when the experiment
inventory is regrouped. "Type I" = could inflate our claim; "type II" = could deflate it.

**E3 — P20 probe**

- The full 1280-d probe is trivial: `p0` (tokenizer) already gives `R²=1.0`, and a
  linear map from the last input patch can produce the target. Reframe E3 around the
  p0-vs-P20 **capacity contrast**, not the full probe.
- Add p0/P20 PCA2/PCA4 with PCA, scaling, and alpha fit inside each training fold
  (current `pca_probe` fits PCA on all phases — leakage).
- Within-band PCA; principal angles between per-band 2-PC subspaces; a shared probe with
  a band one-hot.
- Band-shuffle and phase-shuffle controls; a random smooth target matched in
  dimensionality; report selectivity, not only `R²`.
- Target-trained probe inside the same P20 subspace; if it succeeds, the null is a
  transfer failure, not missing information.
- One causal test: project out the probe's 2-PC/4-PC subspace and measure the forecast
  change; or patch P20 across phases.

**E8 — sufficient statistics**

- State the generative model: non-zero `Δ` is a per-patch phase jump, not a pure tone.
- Dense `Δ` grid (12–16 values); report leave-one-phase-out (interpolation) and
  leave-one-`Δ`-out (extrapolation) separately.
- Input-only / band-only / constant baselines; report phase error, complex `R²`, `Δk`,
  not cosine alone.
- Treat the target coefficient as a product feature `e^{i(φ+TΔ)}`; a negative linear
  probe may mean "the product is not linearly available", not "the map is absent".
- Target-trained probe; quadratic feature map or two-stage decode-then-rotate predictor.
- One intervention: patch P20 across `Δ` and check whether the forecast follows.

**E10 — probe-based predictor**

- `r=1` by construction (true band and amplitude); drop it or label it as guaranteed.
- Decode band and amplitude; compare true-stat, decoded-stat, model, and end-to-end ridge
  predictors.
- Compare against the head (splice P20) and against a phase-random baseline.
- Report phase error and `Δk`; do not claim sufficiency from `r`.

**E0/E1/E2 — framing**

- Use `h=32` and the model-specific native output patch; do not call 32 a patch for
  TimesFM.
- Report the experimental context for Timestral (8,192) separately from its capability
  (32,768).
- Add the patch-aliasing control (E11, appendix) before claiming the lattice pattern is
  not aliasing.

**All experiments**

- Pre-register the band set, PCA-k grid, and metric; report all bands; bootstrap CIs;
  FDR-correct band-wise tests.
- Multiple seeds for toy/probe claims; convergence, not just failure.

### 2.2 Section 3 (probing): sub-question and outcome map

**Sub-RQ.** Are the predictive sufficient statistics for the next 32 samples
`(φ_T, Δ, b)` — equivalently `(z_T, Δ)` — linearly decodable from `P20`, and what
geometry/capacity does that code have? The section separates **information loss** from
**readout/map failure**; it does not claim that the model uses the information.

**Three questions.**

1. Which statistics are decodable: phase `φ_T`, advance `Δ`, target `z_{T+1}`?
2. Is the code a clean 2-D ring, or a distorted / higher-dimensional code?
3. Does decodability reach the model's own forecast? (gap to model `r`; causal test)

**Outcome map.**

| outcome | implication | paper claim |
|---|---|---|
| full probe `R²=1`, `p0=1` | target is a deterministic function of the input; full probe is trivial | not evidence of representation; use `p0` as a positive control |
| `p0` landmark `1.0`, `P20` landmark high, model `r` low | representation sufficient; head does not read it | readout/use failure (`b=5`) |
| `P20` landmark high, PCA2 low, plane angle large | PCA2 is not the ring plane | representation largely sufficient; do not call it 4-D distortion (`b=7/10`) |
| `P20` landmark low, PCA4 high | the 2-D ring plane is insufficient; target-relevant code is ~4-D | 2-D-ring-insufficient / higher-dimensional code (`b=6/11/15`; b14 intermediate) |
| E8 phase `R²≈1`, `Δ` partial, target `R²≤0` | the conditional rotation is not recovered by this linear probe | not linearly recovered by this probe family; scoped to b5/b5.3 |
| target-trained probe succeeds where source fails | the null is probe/subspace selection | narrow the claim; information present |
| causal projection changes the forecast | the probe direction is used | decodability → use |
| causal projection is null | probe direction is epiphenomenal | decodability/use gap |
| E10 fair predictor beats the model | decoded statistics are constructively sufficient | failure is map/readout, not information |
| E10 fair predictor fails | statistics not sufficient, or probe cannot extract them | negative/narrow claim |
| untrained model reproduces the pattern | architecture/init, not learning | adjust the claim |

**Claim boundary.** A positive probe licenses “linearly decodable from `P20` at this
layer, with this probe family, on this distribution”; it does not license “the model
represents it” or “the model uses it”. A null licenses the corresponding negative only
after a target-trained probe and a causal test.

### 2.3 Reviewer-identified evidence gaps

Two clean-context reviewers audited the maintained artifacts. The highest-impact gaps:

- **C1 needs a trivial baseline and a fine off-grid sweep.** Add copy-last-patch,
  zero/mean, and analytic baselines; sweep 0.05–0.1 around 5 and 7–8; state a failure
  threshold and include gray bands (b3/b6.5/b9/b12). Test a dyadic/divisibility predictor,
  not only rectangular-window leakage.
- **C2 uses archived numbers for the b4 headline.** The maintained sweep has no π/4;
  quote π/3 (`r≈0.66`) or add π/4. `r` is phase-blind; report `Δk` and label non-zero Δ
  as a patch-boundary phase jump. Add the continuous-drift vs PM control.
- **C3/E3 labels are too strong.** PCA4 recovers every failing band; b5 is 2-D but
  misaligned, b7/b10 have PCA2 below the landmark plane, b6/b11/b15 need ~4-D, b14 is
  intermediate, b13 is ambiguous. Rename “representation-side” to
  “2-D-ring-insufficient / higher-dimensional code”. Use the local Jacobian as the
  alignment metric; the band-matched residual linearization is rank 2 by construction.
- **E10 is appendix.** `r=1` by construction; the probe is worse than the model at three
  of four bands. Decode band/amplitude and compare to an end-to-end ridge/head before
  any sufficiency claim.
- **Appendix controls are consistency checks.** The toy has no readout probe; DFT uses a
  diagonal basis; aliasing tests only a leakage proxy. Reword accordingly; don't claim
  they rule out mechanisms.

---

## 3. Experiment inventory

### E0 — Pure-tone census (main hook)

- Models: TimesFM 2.5 (ctx 512), Chronos-Bolt (ctx 512), Timestral-209M (ctx 8192).
- Bands: integer 1–15 + off-grid 4.5, 5.3, 6.5, 10.3; 16 phases; horizon 32.
- Metrics: `r`, `khat`, `Δk`; median over phases.
- Outputs: `experiments/0_tsfm_failures/{outputs,figs}`.
- Status: done.
- Paper slot: Fig. 1a (TimesFM examples + census); full galleries appendix.

### E1 — Tokenizer/last-layer geometry (main)

- Bands: 150 bands `0.1..15`, step `0.1`; 32 phases; context 512; tokenizer and last
  block. (The archived step-0.05 sweep is reference only.)
- Metrics: harmonic `R²`, top-2 share, ring radius, adjacent-plane angle.
- Outputs: `experiments/1_anatomy/{outputs,figs}`.
- Status: done.
- Paper slot: Fig. 2 (tokenizer vs last ring; distortion vs misalignment; band-specific
  map); full atlas/continuity/power/coplanarity appendix.

### E2 — Phase-advance sweep (main)

- Conditions: PM, phase-locked non-integer, same-target PM, natural drift.
- Broad sweep: 15 integer + 16 half-integer bands (`0.5..15.5`), 12 advances (`π/6`
  steps), 8 phases; optional 16 phases for selected bands.
- Metrics: `r`, `Δk`, `Δ_out = Δ_in + arg(khat)`, ring R², alignment.
- Working-band stress test (maintained): `b=4` pure `r≈1.017`; at `Δ=π/3` it is
  `r≈0.663`. The archived π/4 alignment/plane numbers are not in the maintained sweep.
- Outputs: `experiments/0_failure/{outputs,figs}`.
- Status: done.
- Paper slot: Fig. 1 (§1: working-band stress test and broad heatmap);
  PM/lock/same-target/advance curves appendix.

### E3 — P20 probe and capacity control (main)

- Bands: 19 bands (integer 1–15 + 4.5, 5.3, 6.5, 10.3); 32 phases.
- Probe: leave-one-phase-out ridge from P20 to the target 2-D Fourier coefficient;
  full/PCA2/PCA4/PCA8/PCA16; shuffled-target control.
- Metrics: held-out R², phase error, amplitude ratio.
- Outputs: `experiments/2_probing/{outputs,figs}`.
- Status: p0/P20 capacity + landmark done; remaining controls: four-landmark
  least-squares, within-band PCA, band/phase shuffle, target-trained probe, causal
  projection (see §2.1).
- Landmark2d (done): p0 = 1.000 at every band; P20 `b=5` 0.947 (PCA2 0.962; model
  `r` 0.139), `b=7` 0.932 (PCA2 0.702), `b=9` 0.973 (PCA2 0.953), `b=10` 0.896
  (PCA2 0.699), `b=6` 0.672 (PCA4 0.981), `b=11` 0.692 (PCA4 0.975), `b=15` 0.392
  (PCA4 0.942). b14 is
  intermediate (PCA2 0.909); b13 is ambiguous. Say “2-D-ring-insufficient /
  higher-dimensional code”, not “no representation”.
- Paper slot: Fig. 3b/Table 1 (p0 vs P20 capacity contrast; the full probe is an oracle,
  not evidence of information survival).

### E4 — Readout subspace and many-to-one (appendix/supporting)

- Bands: 4,5,6,7,8,15; 16 phases.
- Metrics: head Jacobian row space; principal angles between P20 and R_b; ring/PCA4
  energy in R_b; null-space fraction of pure-vs-PM Δh; local row-space alignment.
- Outputs: `experiments/1_anatomy/{outputs,figs}`.
- Status: done.
- Paper slot: Fig. 2/§2 (distortion vs misalignment; rank-2 readout/many-to-one);
  full Jacobian/null-space/principal-angle details appendix.

### E5 — Patched-tone spectral sanity (appendix)

- 8192 samples; bands 4,5,5.3,6,8; 32-sample patches.
- Metrics: integer-bin magnitude/phase; true-coefficient phase advance; leakage-bin beat.
- Outputs: `experiments/3_appendix/{outputs,figs}`.
- Status: done.
- Paper slot: appendix motivation (integer single bin vs non-integer leakage beat).

### E6 — DFT transport-only control (appendix)

- Fixed DFT input, fixed inverse-DFT head; cross-bin coupling α = 0,0.1,0.2,0.3; bands
  4–8; 1200 steps.
- Result: `r≈1`, `dk≈0.001`, ring R²≈0.999 at all α; null result.
- Outputs: `experiments/3_appendix/{outputs,figs}`.
- Status: done.
- Paper slot: appendix consistency check: the task is easy in a diagonal DFT basis;
  do not claim it exonerates TimesFM transport.

### E7 — Raw-waveform toy (main table/appendix)

- `SimTFM`, hidden 64, 2 layers, patch 32, context 512; nonlinear GLU encoder and
  SiLU residual head (defaults).
- Sparse diet: train `{4,8}`, test `4..8`; window α=0,0.5,1.0; 2000 steps.
- Result: b4/b8 `r≈1`; b5/6/7 `r≈0.001–0.009`; ring R² 0.73–0.98; window no effect.
- Outputs: `experiments/3_appendix/{outputs,figs}`.
- Status: done; no readout probe on the toy yet. Dense-diet control **TODO** (U5).
- Paper slot: appendix consistency check; do not claim it establishes the mechanism.

### E8 — Sufficient-statistics probe (main)

- Bands: 4,5,8,5.3; advances 0,π/6,π/3,π/2,2π/3,π; 16 phases.
- Probes: phase (LOO phase), Δ (leave-one-Δ-out), target coefficient
  (leave-one-Δ-out); ridge.
- Result: phase R²≈1; Δ cosine 0.62–0.80 (b5.3 0.420; constant baseline 0.387); target
  R² b4 0.619, b8 0.643, b5 -0.106, b5.3 -0.221.
- Outputs: `experiments/2_probing/{outputs,figs}`.
- Status: done on the revin path; dense-Δ/input-only/target-trained controls **TODO**
  (U1/U2).
- Paper slot: Fig. 3b/Table 1.

### E10 — Probe-based predictor (appendix, inconclusive)

- Goal: test whether decoded sufficient statistics are sufficient for forecasting.
- Data: same grid as E8 (bands 4,5,8,5.3; advances 0..π; 16 phases); P20 states.
- Probes: decode `b` (or per-band known), `φ_T`, `Δ`; ridge; leave-one-Δ-out.
- Predictor: `x_hat(t)=sqrt(2) cos(2π b_hat t/32 + φ_T_hat + Δ_hat)`.
- Compare: probe-based predictor vs model forecast; oracle true-stat predictor; P0 probe
  as control.
- First result: `r=1` by construction (true band and amplitude); use `Δk`. Probe `Δk` =
  0.414 (b4), 0.730 (b5), 0.409 (b8), 0.665 (b5.3); model `Δk` = 0.345, 0.405, 0.912,
  0.534. The probe is worse at b4/b5/b5.3 and better only at b8; not a sufficiency result.
- Next: decode band and amplitude; compare to an end-to-end ridge and the head.
- Outputs: `experiments/2_probing/outputs/predictor.json`.
- Status: first run done; **appendix, not main**.
- Paper slot: appendix negative result; one limitations sentence.

### E9 — Two-patch minimal map (exploratory, not in paper)

- Data: `b=1..15` step 0.5, `Δ=0..2π` step π/6, 8 phases; two-patch input, third-patch
  target.
- Models: GLU, 2-layer GLU, 2-token transformer, linear; factorized MLP frequency/phase
  heads.
- Result: GLU/GLU2 fail held-out bands; transformer interpolates Δ (~0.74) and local
  pairs (~0.83) but not held-out bands (~0.3); factorized MLP local b MAE 0.06, held-out
  band 0.8–1.5.
- Outputs: `experiments/9_two_patch_map/`.
- Status: exploratory; **not in current paper scope**. Keep local; do not cite in main
  text.

### E11 — Patch-aliasing control (appendix)

- Question: does a simple patch-aliasing model predict the observed band set?
- Protocol: model the 32-sample input patch as a rectangular window with DFT leakage /
  aliasing; predict which bands should fail; compare with the observed set
  (`b=4,5,5.3,7,8,10.3,15`). Include a linear/DFT tokenizer + fixed readout as an
  architecture control.
- Metrics: exact band-set match; rank correlation / AUC of predicted vs observed
  failure; sensitivity to the window and patch size.
- Outputs: `experiments/11_aliasing/`.
- Status: TODO; appendix only.
- Paper slot: appendix control for the "this is just aliasing" objection (see
  `docs/README.md` §3).

---

## 4. Unfinished experiments (TODO)

### U0 — TimesFM 2.5 training task and output patch (done)

Verified from the model card, `config.json`, and `timesfm_2p5_torch.py`: input patch
32, output patch 128, 4 input patches per output, context 16,384; trained on next
128-step output patches in parallel over patch positions. Our 32-sample target is the
first quarter of the output patch. Chronos-Bolt: input 16, output 64; Timestral: input
32, output 1,024, context 32,768. Citations are in `docs/README.md`.

### U1 — Revin-aligned sufficient-statistics probe (highest priority)

**Why.** E8 captures P20 from a direct forward pass. The deployed TimesFM forecast applies
internal revin to each patch and reverses it on the output. The sufficient-statistics
numbers must be replicated on the actual path.

**Protocol.**

1. Use `model.forecast(horizon, contexts)` or `model.model.decode`; register a hook on
   `stacked_xf[-1]` to capture the last-token state after revin.
2. Same bands (`4,5,8,5.3`), advances (`0..π`, ≥6 values), phases (16).
3. Same probes: phase, Δ, target; leave-one-Δ-out; ridge.
4. Compare raw vs revin: phase R², Δ cosine, target R².
5. Report whether the qualitative pattern (phase high, Δ partial, target negative at
   b5/b5.3) survives.

**Outputs.** `experiments/8_sufficient_stats/outputs/stats_revin.json`; a small table in
the paper/appendix.

**Success criterion.** The phase/Δ/target ordering is unchanged; if it changes, revise
the claim and report both.

### U2 — Multi-seed robustness

- E8: seeds 0,1,2; same bands/advances/phases; report mean±std for phase R², Δ cosine,
  target R².
- E7: seeds 0,1,2; sparse diet `{4,8}`; window α=0,0.5,1.0; report `r` and ring R² at
  b4–b8.
- Convergence check: final train loss / variance explained; do not report underfit runs
  as mechanism.

**Outputs.** Updated JSON with `seed` arrays and a mean±std table.

### U3 — Consolidated main figures and table

No new inference; build from E0–E4/E8 outputs.

- **Fig. 1** (2 panels): (a) TimesFM pure-tone examples/census (b5 vs b5.3 vs b7/b8);
  (b) conditional circle-map schematic + sufficient statistics.
- **Fig. 2** (2–3 panels): (a) tokenizer vs last-layer ring (working + failing);
  (b) distortion vs misalignment scatter/table (harmonic R²/phase error vs alignment
  `r`); (c) per-band map / LOBO residual.
- **Fig. 3** (3 panels): (a) broad advance heatmap (subset of bands if needed);
  (b) sufficient-statistics probe (phase/Δ/target); (c) capacity-controlled P20 probe
  (full/PCA2/PCA4) and/or many-to-one null fraction.
- **Table 1**: sparse-toy + probe summary, or experiment/claim matrix.

### U4 — Cross-model sufficient-statistics appendix (optional)

- Models: Chronos-Bolt (patch 16), Timestral-209M (patch 32).
- Bands: representative working/failing per model; advances 0..π (≥6); 16 phases.
- Probes: phase, Δ, target; same ridge protocol; adapt context/patch.
- Expected: phase decodable; Δ partial; target map not generalizable. If a model differs,
  report it as a scope limit, not a universal claim.

**Outputs.** `experiments/8_sufficient_stats/` cross-model JSON or a new appendix script.

### U5 — Dense-diet toy control (optional appendix)

- Train `SimTFM` on all integer bands 1–15 (dense) vs sparse `{4,8}`; test 1–15.
- Same window α=0; 2000–3000 steps; 2 seeds.
- If dense removes the failure, the toy supports coverage; if not, the toy failure is
  architectural/optimization. Report either.

**Outputs.** `experiments/7_raw_leakage/` dense JSON/figure.

### U6 — Writing

- 4 pages + appendix; AAAI template; double-blind.
- Page budget: formalization/phenomenon 1.0; anatomy 1.0; probing 1.25;
  implications/limitations 0.75; figures/references 0.5.
- Title: *Time Series Foundation Models Struggle on Circle Maps*.
- Abstract: 4 sentences (formalization/phenomenon, anatomy, probing, implication).
- Citations to add: TimesFM (Das et al., 2024), Chronos (Ansari et al., 2024), TinyCast,
  Reverso.
- Verify TimesFM 2.5 objective/output length (U0) before the anatomy paragraph is final.
- Limitations: pure tones, TimesFM main, linear probes, toy scale, no full circuit, no
  data-side causal claim.

---

## 5. Appendix experiment list

| Appendix item | Content | Settings / status |
|---|---|---|
| A1 | Full pure-tone census + galleries | E0; TimesFM/Bolt/Timestral; done |
| A2 | Ring geometry summary / continuity | E1; 150 bands, 32 phases; archived 299-band atlas |
| A3 | PM / phase-locked / same-target / advance curves | E2; 31 bands ×12 advances + selected curves; done |
| A4 | Full P20 probe / shuffled / PCA-k | E3; 19 bands; done |
| A5 | Readout Jacobian / principal angles / many-to-one | E4; bands 4,5,6,7,8,15; done |
| A6 | Spectral sanity: integer bin vs leakage beat | E5; 8192 samples; done |
| A7 | DFT diagonal-basis consistency check | E6; α sweep; positive control; done |
| A8 | Raw toy: sparse + dense diet | E7; sparse done; dense TODO |
| A9 | Cross-model sufficient statistics | U4; optional/TODO |
| A10 | Revin vs raw forward | U1; TODO |

---

## 6. Metrics and protocols

- **Forecast metrics.** `r = |z(pred)|²/|z(true)|²` (phase-blind); `khat = z(pred)/z(true)`;
  `Δk = |khat-1|`. Median over phases.
- **Ring metrics.** Harmonic fit from phases `0,π/2,π`; held-out `R²`; top-2 share;
  radius; phase coherence; in-plane angular residual.
- **Misalignment metrics.** Principal cosines between P20 and `R_b`; ring/PCA4 variance
  captured by `R_b`; many-to-one null fraction (head Jacobian row space).
- **Probe protocol.** Ridge; leave-one-phase-out for phase; leave-one-Δ-out for Δ/target;
  standardize on train; alpha by inner LOO; shuffled-target control.
- **Protocol constants.** Patch 32; context 512 (FM native context in appendix);
  horizon 32; 16 or 32 phases; fixed seeds.
- **Revin.** FM sufficient-statistics claims must be replicated with the deployed revin
  path; raw-forward results are a caveat until U1 is done.

---

## 7. Paper outline (4 pages)

1. **Introduction** — formalize the context-conditioned rotation family (next 32
   samples, `h=32`; TimesFM native output patch 128); continuation as the basic case;
   GIFT-Eval vs pure-tone failure; working bands fail under a controlled phase advance;
   the gap; contributions.
2. **Anatomy** — analyzer/tokenizer → context aggregation/routing → readout; shared by
   patched and frequency-domain TSFMs; focus TimesFM 2.5; tokenizer ring; last-layer
   phase code with distortion; distortion vs misalignment; band-specific map.
3. **Probing** — phase/Δ/target probes; phase decodable, Δ partial, target map not
   generalizable; capacity control (rank-2 readout vs ~4D code); probe-based predictor
   (decode statistics and synthesize). Toy/DFT controls move to appendix; representation
   alone is not sufficient.
4. **Implications** — benchmark blindness; local interpolation vs frequency
   generalization; open questions (no circuits, no cause of distortion/misalignment);
   limitations.

Figures: Fig. 1 phenomenon/formalization; Fig. 2 anatomy/geometry; Fig. 3 probing/map;
Table 1 summary.

---

## 8. Non-claims and risks

- No "all TSFMs"; TimesFM main + cross-model appendix.
- No full circuit localization; no formal memorization test.
- No distance-based novelty metric.
- No data-side causal claim from the FM alone; the toy is the controlled evidence.
- No claim that the model has no circle map; the claim is **no stable, general
  context-conditioned rotation family**. "Circle map" is shorthand for the phase-only
  reduction.
- No claim that all OOD inputs must work; PM is a controlled, information-sufficient
  stress test, and we state the OOD caveat.
- Risk: revin may change the probe numbers; if so, report both and narrow the claim.
- Risk: linear probes may understate information; phase probe is near-perfect, so target
  failure is not a generic capacity artifact.
- Risk: toy scale; the toy demonstrates the pattern, not the full mechanism.

---

## 9. Order of work

1. **U0 verify TimesFM objective/length** — protects the anatomy paragraph.
2. **Improve E10 probe-based predictor** — amplitude-aware/nonlinear/shared probe; this
   is the strongest information-preservation test.
3. **U1 revin-aligned E8/E10** — protects the main claim.
4. **U2 multi-seed** — protects E7/E8/E10.
5. **U3 consolidate figures/table** — no new inference.
6. **U6 write 4-page draft** — use current numbers; mark U1/U2 as robustness.
7. **U4/U5 optional appendix** — only if time and space.
8. Final: pre-commit, pytest, anonymous release.
