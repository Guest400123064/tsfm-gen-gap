# Related work and positioning

**Paper**: *Time Series Foundation Models Struggle on Circle Maps* (AI4TS @ AAAI-27
workshop; 4 pages; double-blind).

**Scope.** One question: do TSFMs learn a **context-conditioned rotation family** on a
pure tone, or only a small support of it? We probe TimesFM 2.5 as the main model, with
Chronos-Bolt and Timestral as appendix replications.

This is the single related-work document. The full bibliography is in
[`references.md`](./references.md); the AAAI LaTeX source and figures are in
[`paper/`](./paper/). The experiment plan and the refactor backlog are in
[`../.agents/PLAN.md`](../.agents/PLAN.md).

---

## 0. The claim in one paragraph

TimesFM 2.5 scores highly on aggregate benchmarks, yet fails on the simplest
continuation of a pure tone at a structured set of integer cycles per 32-sample input
patch. Phase is linearly decodable from the last-block state; `Δ` is above a
constant-mean baseline only at some bands; the target coefficient is not recovered at
`b=5/5.3` by this linear probe. The last-block state keeps a low-dimensional phase code
at most bands, but some rings are distorted. The band-matched residual linearization is
rank 2 by construction; its alignment with the ring co-varies with failure, but `b=4` is
a counterexample to alignment being sufficient. The failure is not a simple
information-loss gap, and not a 2-D capacity gap.

**What we do not claim.** We do not claim that TSFMs fail on all synthetic data, that
frequency shift has never been studied, that the model has no phase representation, or
that the model "does not represent the map". The defensible claim is narrower: a
band-resolved failure, a controlled phase-advance stress test, and a geometry/readout
dissociation.

**Nearest neighbors.** No paper in our arXiv search makes the exact claim. Three must be
cited and distinguished:

| work | already shows | does not show |
|---|---|---|
| **2510.19236** Yu et al., *Implicit biases of design choices* | patch size × motif misalignment introduces aliasing; patch size changes effective periodicity | band-resolved lattice, `Δ`, internals, held-out-`Δ` map |
| **2511.05619** Wang et al., *Frequency Matters* | spectral shift (seen vs unseen bands) degrades TSFMs | integer lattice, phase, internals, forecast path; bands are coarse |
| **2609.34316** Yang et al., *Dynamical Parameters* | across 9 TSFMs, accessibility can be >0.95 while forecast response is ~0.46 | cycles-per-patch lattice, `Δ`, ring geometry, rank-2 readout |

---

## 1. Theme: benchmark blindness and structured failure

**Core citations**

- **GIFT-Eval (2410.10393)** — 23 datasets, ~144k series, 177M points, 7 domains, 97
  configurations. TimesFM 2.5 leaderboard entry ≈0.490 CRPS / 0.705 MASE (recomputed from
  the public result tables). The benchmark is the contrast case: high aggregate score,
  no pure-tone stratum.
- **2606.18367** — regime-stratified evaluation on traffic data: aggregate MAE ≈3 mph
  hides transition-regime MAE ≈11 mph, and nominal 90% coverage falls to 55%. The
  closest methodological ally for "the average hides the failure region".
- **2410.12360** — OOD scaling laws: ID gains can reduce OOD scalability. Useful for
  "not a capacity gap", but the OOD sets are real-data domains, not a function class.
- **2510.13654** — train/test and temporal leakage inflate zero-shot scores.
- **2505.19397** — adversarial robustness: small perturbations flip trends; longer
  context can increase susceptibility; aggregate accuracy says nothing about where.
- **2510.16060** — calibration: TSFMs are often well calibrated but degrade under long
  autoregressive rollout. Cite as "accuracy is not deployment behavior", not "TSFMs are
  miscalibrated".

**Position.** A benchmark built from real series measures a different object from a
controlled function class. A pure tone at a given integer band is a measure-zero stratum;
its failure is invisible to the aggregate. This is the motivation for a designed probe,
not a claim that GIFT-Eval numbers are wrong.

---

## 2. Theme: synthetic periodic and simple-function failures

These are the papers a reviewer will use to say "this is already known". Each is real;
none has our object.

**Core citations**

- **2501.00889** Datta Gupta, *Noisy periodic time series*. TimesFM, Lag-Llama, Chronos,
  Moirai vs FFT and AR; sums of 1–20 sinusoids; SNR 2–30 dB; sampling ratios 2.1–20;
  context 512, horizon 64. AR wins on arbitrary rationals; TSFMs collapse when the
  context misses a full cycle and worsen with more components, lower SNR, lower sampling
  rate. **Missing:** frequency as cycles-per-patch, integer structure, phase, internals.
- **2610.02058** Ghoroghchian et al., *SimpleTimeBench*. 28 generative processes including
  sine, sawtooth, square, triangle, Fourier mixtures, damped/growing sine, chirp, and
  trends. Chronos-2, Moirai, Toto fail on periodic/trend primitives; mean-reversion score
  0.66–0.80 (ideal 0.5); path-volatility ratio 1.88–2.20 (ideal 1.0). **Missing:**
  frequency resolution, phase, internals; aggregate error only.
- **2511.05619** Wang et al., *Frequency Matters*. Industrial task plus controlled
  sinusoid sums; frozen MOMENT-small + linear head; seen vs unseen coarse bands. Unseen
  bands are worse (FaultDetectionB 1.129→2.005 MSE); they read it as frequency
  memorization. **Missing:** integer lattice, phase, internals, forecast path.
- **2409.10840** Potosnak et al., *Implicit reasoning*. Synthetic basis-function
  composition; 13 models trained in-distribution; PatchTST best at additive composition;
  patch length matters; good MAE can coexist with a straight-line output.
- **2502.06037** Potosnak et al., *Compositional reasoning in TSFMs*. Sinusoids
  `a sin(b2πt)`, `b ∈ [3,32]`; patch-based T5/PatchTST compose; tokenization is the most
  damaging design knob; model size does not buy reasoning.
- **2608.14106** Wan et al., *Forecast collapse*. 1,000 equities; near-flat forecasts and
  poor cross-sectional ranking on low-predictability targets. Same meta-claim on a
  cross-series axis, not frequency/phase.

**Position.** The existence of a sine/periodic failure is not new. Our delta is the
**resolution** (integer cycles per patch, non-monotone band pattern), the **controlled
`Δ`**, and the **internal geometry/readout**. The paper must state this explicitly.

---

## 3. Theme: the patch lattice and design choices

**Core citations**

- **2510.19236** Yu et al., *Implicit biases of design choices for TSFMs*. Patch size sets
  a temporal/frequency bias; when motifs do not align with the patch size, patching
  introduces aliasing that distorts frequency content and changes effective periodicity.
  This is the closest mechanism prior and the paper's main "just aliasing" objection.
- **2310.10688** Das et al., TimesFM. Decoder-only patched transformer; input patch 32,
  output patch 128 (4 input patches per output); context 16,384; trained on next
  128-step output patches. Our 32-sample target is the first quarter of that output.
- **2403.07815** Ansari et al., Chronos; **`amazon/chronos-bolt-base`** model card.
  Chronos-Bolt: input patch 16, output 64 × 9 quantiles, context 2,048; no dedicated
  paper, cite the card/repo.
- **`mistralai/Timestral-209M`** model card/repo. Input patch 32, output 1,024, context
  32,768; our experiments use 8,192, which is a choice, not the model's capability.
- **2608.15767** TinyCast; **2602.17634** Reverso. Efficient forecasters useful for the
  analyzer → routing → readout taxonomy; TinyCast is conv/spectral-period, not a
  transformer; Reverso is a long-convolution/linear-RNN hybrid. Do not over-cite them as
  "frequency-domain transformers".

**Position.** The band pattern is consistent with a divisor/non-divisor effect on the
32-sample input patch, but a naive aliasing/low-pass story predicts degradation with
frequency, whereas `b=7` fails while the higher `b=8` works and `b=5.3` works while
`b=5` fails. The paper must **test** a patch-aliasing model (E11, appendix) rather than
assert the mechanism. If a simple aliasing model predicts the exact band set, the
mechanism moves to the tokenizer; if not, the map/readout story is strengthened.

**Horizon convention.** Say "next 32 samples", not "next patch", unless the model's
native output patch is named. `h=32` is one TimesFM input-patch length and the first
quarter of its output patch. Cross-model tables must state input/output patch and the
experimental context.

---

## 4. Theme: internal geometry and interpretability of TSFMs

**Core citations**

- **2609.34316** Yang et al., *Dynamical Parameters*. Nine frozen TSFMs; 13 laws over
  trend, oscillation, dual tone. 42/63 model–parameter cells reach accessibility >0.95,
  but median normalized forecast response is 0.46; input-induced state changes have
  median cosine 0.028 with the required local edit, while direct hidden edits recover
  the response. **This is the strongest novelty threat**: it already shows "accessible
  in the state, not expressed in the forecast". Our differences: cycles-per-*patch*
  rather than cycles-per-*context*, integer lattice, per-patch `Δ`, held-out-`Δ` map,
  ring/readout geometry.
- **2511.15324** Pandey et al., *Internal semantics of TSFMs*. Seven concepts; layerwise
  linear probes; early layers capture local time-domain structure; spectral and
  time-warping parameters are the least linearly recoverable; composition degrades.
  **Tension:** we find phase nearly perfectly decodable. The likely reconciliation is
  pooled sequence embedding vs last-block per-token state, and phase vs
  frequency/amplitude parameterization. State it as a probe-target difference.
- **2602.01605** Bao et al., *Universal redundancies*. 28% of heads ablatable at ≤6%
  MASE/CRPS cost; low-stable-rank "sharp" heads implement context parroting; diffuse
  heads produce mean-regression/seasonality bias. A concrete bridge: is the
  seasonality-bias head the same head whose readout subspace is misaligned with the
  phase manifold?
- **2607.00956** Chemeris et al., *Aionoscope*. Across 37 model+adapter systems,
  component presence is easy to probe but dense state (timing, phase, amplitude,
  frequency) is not; best dense `R²` 0.689 vs 0.999 oracle.
- **2605.06361** Pagani et al., *Chronos frequency understanding*. MDL probes; frequency
  content is present and partly separable, with regimes where representation quality
  degrades.
- **2603.10071** Mishra, *Chronos SAEs*. Depth hierarchy; early layers low-level
  frequency, mid-encoder change detection; Chronos relies on abrupt-dynamics detection
  rather than periodic-pattern recognition.
- **2605.05151** Yıldırım, *Superposition is not necessary*. SAEs on PatchTST; sparse,
  stable representations; interventions barely perturb forecasts. Consistent with a
  shallow per-token map and with "probe success ≠ causal use".
- **2604.16428** Choi et al., *Non-stationarity in TSFM embeddings*. Controlled AR(1)
  windows; detectability degrades smoothly with shift strength; model-specific failure
  modes. Same toolkit (linear probes on frozen embeddings), different variable.
- **2409.12915** Wiliński et al., *Representations and interventions*. Block-like layer
  redundancy; latent steering can add periodicity/trend. The nearest TSFM analogue of
  direction analysis, but it creates structure on ordinary inputs and does not diagnose a
  failure.

**Position.** The "information is accessible but the output does not use it" phenomenon is
already documented (2609.34316). Our contribution is the **band-resolved localization**:
the lattice, the controlled `Δ`, the ring/readout geometry, and the 2-PC vs 4-PC
capacity contrast. Do not claim the accessibility–response gap as new.

---

## 5. Theme: function-class generalization and theory

**What counts as evidence that a transformer learned an algorithm**

1. **Held-out functions from a continuous family** — Garg et al. (2208.01066), simple
   function classes; their finite-`n_w` memorization control is the cleanest way to
   separate interpolation from lookup.
2. **Held-out points of a finite domain with zero train loss on the rest** — Nanda et al.
   (2301.05217), modular addition; reverse-engineer the Fourier circuit; probes alone are
   never sufficient.
3. **A recovered mechanism that predicts rather than postdicts** — von Oswald et al.
   (2212.07677) construct a gradient-descent step; Zhou et al. (2310.16028) use RASP
   programs; the mechanism must make a falsifiable prediction.
4. **A sample-complexity curve in the number of distinct tasks** — Garg's `n_w` sweep.
   This is the highest-value missing control in our setting: sweep the number of
   distinct training `Δ` values and plot held-out error.

**Core citations**

- **2208.01066** Garg et al., *What can transformers learn in-context?* Function-class
  test; held-out functions; `n_w` memorization control.
- **2310.16028** Zhou et al., *What algorithms can transformers learn?* Length
  generalization; RASP; explicit constructions; a counterexample to min-degree.
- **2301.05217** Nanda et al., *Progress measures for grokking*. Full reverse engineering
  of modular addition; Fourier circuit; causal progress measures.
- **2212.07677** von Oswald et al., *Transformers learn in-context by gradient descent*.
  Constructive weight identity; linear self-attention.
- **2505.14808** Kwon et al., *OOD generalization of ICL: a low-dimensional subspace
  perspective*. Generalization to unseen task directions is provable when the pretraining
  support spans them; a single Gaussian leaves risk angle-dependent.
- **2510.09776** Zhou et al., *Why do transformers fail to forecast time series
  in-context?* Linear self-attention cannot beat the optimal linear predictor; CoT
  collapses to the mean. A representational lower bound, not our setting (linear
  attention, Gaussian AR).
- **2606.03645** Wen et al., *The Shape of Addition*. The methodological template:
  paradox → analytic coordinates → named geometric object → one-parameter error law →
  causal steering → intervention. Load-bearing convention: every geometric claim is
  answered by a curve with a parameter or an intervention, and the predicted curve is
  stated before the fit.
- **2302.11055** Abbe et al., *Leap complexity and saddle-to-saddle dynamics*. Targets
  requiring a product feature are learned only after a saddle; computing `cos(φ+Δ)` from
  separable codes requires the trig product. This is the best available account of
  "ring present, `Δ`-conditioned rotation absent", and it predicts the fix: more coverage,
  not more depth.

**Theory of the 2-D ring.** For `x_t = A cos(ωt+φ)`, the exact one-step predictor is
`x_{t+1} = 2cos(ω)x_t − x_{t−1}`. The predictive state is `(cosφ, sinφ) ∈ S¹` up to a
linear change of basis; the observation is a linear functional of that state; the rotation
is the Koopman operator restricted to the invariant 2-D subspace. A 2-D ring is therefore
**forced** for any exact finite-state predictor, not an accidental geometry. Cite this
order-2 recurrence as the load-bearing statement.

**Takens.** Appropriate as a sufficiency remark, not as a mechanism. Delay embedding says
a generic smooth observation of a deterministic system with state dimension `d` is
injectively embedded by `m ≥ 2d+1` delays; for a sinusoid this yields a closed curve. It
is about identifiability from observations, not what a network learns or prefers; it is
trivial here (the state is already 2-D), requires noise-free dynamics, and our model sees
16 patches rather than a scalar delay series. Mention it in one parenthetical; never write
"the model implements a delay embedding".

**Is held-out frequency a fair test?** It is fair if the paper states the regime:
interpolation on a covered `S¹` (the standard held-out-function test) or extrapolation
from a sparse grid. Three confounds: `Δ = 2πb` collapses frequency and advance; frequency
is confounded with target hardness; the pretrained model's training measure is
unobserved. The `r(5.3)≈1` vs `r(5.0)≈0.14` razor is the strongest difficulty-matched
control. Report coverage as a number, label interpolation/extrapolation per cell, and add
the `n_w` curve.

**Framing options.** Ranked: (1) "a TSFM learns the predictive state, not the predictor";
(2) "the transport coordinate is categorical where the task needs it continuous";
(3) "which tones a TSFM can transport is set by training support, not frequency or
capacity". Write (1) as the headline, (2) as the mechanism, (3) as the quantitative law.

---

## 6. Theme: probing methodology

**Core distinction.** Decodability ≠ representation ≠ use. A probe can succeed on
information that is epiphenomenal; a probe can fail on information that is encoded
nonlinearly or in another subspace; a model can use a direction that a probe does not
isolate.

**Core citations**

- **2102.12452** Belinkov, *Probing classifiers*. A probe score is meaningless without a
  baseline/skyline and a stated property; separate correlation from causation.
- **1909.03368** Hewitt & Liang, *Control tasks*. Selectivity = target accuracy − control
  accuracy. An MLP gets 97.3 POS vs 92.8 control (selectivity 4.5); a linear probe gets
  97.2 vs 71.2 (selectivity 26.0). Dropout does not fix selectivity; small hidden states,
  small training sets, weight decay do.
- **2004.03061** Pimentel et al., *Information-theoretic probing*. Accuracy is not mutual
  information; a probe is a lower bound; control tasks are the baseline.
- **2003.12298** Voita & Titov, *MDL probing*. Complexity-aware probing; simpler probes
  can only underestimate information.
- **2006.00995** Elazar et al., *Amnesic probing*. High probe accuracy is not correlated
  with task importance; remove the property and measure behavior; remove random
  directions as a control; restore the property to check selectivity.
- **2510.09794** Huang & Chang, *Causality ≠ decodability*. Final-layer object tokens can
  be highly decodable but functionally inert; middle-layer tokens can be weakly decodable
  but causally effective.
- **2609.01048** Xun, *Lagged coupling*. Across Pythia 160M–12B, a linear probe reads the
  target from step 1,000, while steering along the same direction is null-equivalent in
  43/48 cells.
- **2407.13765** Jin & Rinard, *Latent causal probing*. Probing needs a causal model and
  a valid baseline; a negative result against one baseline is not a rejection.
- **2609.02893** Yoo & Skapars, *Probe generalization as subspace selection*. A
  source-trained probe fails OOD, but a target-trained probe inside the same source PCA
  subspace succeeds; the information is present and the probe's subspace is wrong.
- **2605.18537** Modell, *Manifold probe*. A linear probe can miss a curved manifold;
  "four PCs are needed" may mean a 2-D ring embedded as a curve in a 4-D subspace.

**Audit of our probes**

- **E3.** `p0` (tokenizer) already gives `R²=1.0`, and a full 1280-d P20 probe is
  trivial. The real signal is the capacity/geometry contrast: p0 landmark/PCA2 = 1.0 at
  every band. At P20, `b=5` is 2-D but misaligned (L .947, PCA2 .962, PCA4 .999, model
  `r` .139); `b=7/9/10` have L .932/.973/.896 above PCA2 .702/.953/.699 (PCA2 is not the
  ring plane at b7/b10); `b=6/11/15` need a 4-D code (PCA4 .981/.975/.942); `b=14` is
  intermediate (PCA2 .909).
  Reframe E3 around this, not “failing bands are 4-D”. Add four-landmark least-squares,
  within-band PCA, band/phase shuffles, a target-trained probe, and one causal
  projection.
- **E8.** Non-zero `Δ` is a per-patch phase jump, not a pure tone; `Δ` and `b` are
  confounded in the continuation case. Leave-one-`Δ`-out with six values is
  extrapolation with 16 test samples; the target coefficient is a product feature
  `e^{i(φ+TΔ)}`, so a negative linear probe may mean "the product is not linearly
  available". Add a dense `Δ` grid, input-only/band-only baselines, and one intervention.
- **E10.** `r=1` by construction (true band and amplitude); it cannot distinguish a
  perfect predictor from a phase-random one. Decode band and amplitude; compare
  true-stat, decoded-stat, model, and end-to-end ridge predictors; report phase error and
  `Δk`.

**Defensible wording.** A null target probe licenses "not linearly decodable from P20, on
this stimulus distribution, with this probe family, at this layer and token", not "the
model does not represent the map". A positive probe licenses "there exists a linear
readout", not "the model uses it". The paper's claim should be a dissociation, not an
absence.

The full refactor checklist is in [`../.agents/PLAN.md`](../.agents/PLAN.md) §2.1.

---

## 7. Contribution and non-claims

**Contributions**

1. **Band-resolved counterexample on the patch lattice.** Integer-cycle pure tones
   `b=5,6,7,9,10,11,13,14,15` fail while `b=4,8` and off-grid `b=5.3,10.3` work; `b=7`
   fails while the higher `b=8` works. The pattern is non-monotone in frequency and is a
   designed stratum that GIFT-Eval does not contain.
2. **Controlled phase-advance stress test.** Adding a per-patch `Δ=π/3` degrades working
   `b=4` (`r≈1.017→0.663`); `b=8` also dips (`0.997→0.265` at `2π/3`). The response is
   band-specific and non-monotone; the failure is not one bad frequency. The stimulus is
   a patch-boundary phase jump, hence OOD relative to continuous series.
3. **Anatomy separating geometry from a simple information-loss story.** The last-block
   state keeps a phase code at most bands; some rings are distorted; the band-matched
   residual linearization is rank 2 by construction and its alignment co-varies with
   failure. Phase is linearly decodable; `Δ` is weak at some bands; the target map is not
   recovered at `b=5/5.3` by this probe. The tokenizer has a clean 2-D code; at `b=5` the
   2-D code is present but the head/readout fails; at `b=6/11/15` the 2-D ring plane is
   insufficient.

**What is not new.** TSFMs fail on synthetic periodic/simple tasks (2501.00889,
2610.02058, 2409.10840, 2502.06037, 2608.14106); spectral shift/frequency OOD
(2511.05619); patch aliasing/design biases (2510.19236); accessibility vs response
(2609.34316); benchmark blindness (2606.18367, 2410.10393, 2410.12360); internal geometry
of TSFMs (2511.15324, 2604.16428, 2602.01605, 2607.00956, 2605.06361).

**Reviewer objections**

- *"This is just aliasing."* Aliasing predicts degradation with frequency; we see a
  non-monotone pattern (`b=7` fails, `b=8` works; `b=5` fails, `b=5.3` works). Test a
  patch-aliasing model (E11) before claiming the lattice is not aliasing.
- *"This is just spectral shift."* 2511.05619 uses coarse bands and a frozen encoder +
  linear head; it does not resolve the integer lattice, phase, or the forecast path. Our
  `b=5` vs `b=5.3` razor is a difficulty-matched control.
- *"Accessibility vs response is already known."* 2609.34316 shows it at
  cycles-per-context with a general framework; we show it at cycles-per-patch with `Δ`,
  ring geometry, and a rank-2 readout.
- *"Synthetic toy, not real data."* The claim is a function-class claim, not a benchmark
  claim; GIFT-Eval is the contrast case; the toy is the causal control. State the scope.
- *"A probe null is not evidence."* Agree; use the dissociation wording, target-trained
  probes, input-only baselines, and one intervention.
- *"One model."* TimesFM 2.5 is main because the readout-subspace analysis needs a fixed
  head; Chronos-Bolt and Timestral are appendix replications, not universality.

**Suggested abstract sentence.** "We show that a strong TSFM, despite high aggregate
benchmark scores, fails on the simplest continuation of a pure tone at a structured set
of integer cycles per input patch, that working bands also fail under a controlled phase
advance, and that the failure is not a loss of phase information: phase is linearly
decodable, but the last-layer geometry is distorted and the head's rank-2 readout does
not implement the context-conditioned rotation."

---

## 8. Open questions

- Which is the cause of the band pattern: tokenizer aliasing, last-layer distortion, or
  readout misalignment? The E11 aliasing control and the E3 capacity controls are the
  first cuts.
- Is `Δ` coded categorically (a finite set of per-band readout planes) or continuously
  but noisily? A dense-`Δ` sweep and a probe-based predictor are the tests.
- Does the toy reproduce the pattern at convergence, across seeds, and under a dense diet?
  The paper's causal claim depends on this.
- Is the failure specific to patching, or does it survive a DFT tokenizer? E6 says
  transport alone is not the failure; the tokenizer control is still open.
- What is the right theory: leap complexity/saddle-to-saddle, `S¹` equivariance, or a
  coverage law? The order-2 recurrence gives the representation; the map's failure still
  needs a learning-theoretic account.

---

## 9. Repository conventions

- `docs/README.md` (this file) — related work and positioning.
- `docs/references.md` — full bibliography with links.
- `docs/paper/` — AAAI-27 LaTeX source, style files, and figures.
- `../README.md` — paper skeleton and current claims.
- `../.agents/PLAN.md` — experiment design, gaps, and refactor backlog.
- `../src/gap/` — probe/data/metric harness; `../experiments/` — numbered experiments.
- Experiment reports and docs are in English; discussion with the author is in Chinese.
- Commits use the anonymous identity while the paper is under review.
