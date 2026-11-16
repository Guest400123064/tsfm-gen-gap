> **Note:** This is an earlier narrative. The current draft is
> [`docs/blog/README.md`](blog/README.md); numerical claims below are superseded by the
> artifacts under `experiments/`.

# Related work and positioning

**Paper**: *Time Series Foundation Models Generalize with Holes on Circle Rotations*
(AI4TS @ AAAI-27 workshop; archived earlier analysis; the current draft is `blog/README.md`).

**Scope.** One question: does a time series foundation model learn a context-conditioned
rotation family on pure tones, or only a small support of it? TimesFM 2.5 is the main
model. Chronos-Bolt and Timestral form a 19-band behavioral replication.

The full bibliography is in [`references.md`](./references.md); the paper's BibTeX
database is [`paper/references.bib`](./paper/references.bib). The current draft is
[`blog/README.md`](blog/README.md); the experiment map is
[`../experiments/README.md`](../experiments/README.md). Archived paper sources are under
[`paper/`](paper/).

---

## 0. Superseded claim (provenance only)

TimesFM 2.5 fails on a structured, non-uniform subset of pure-tone next-patch forecasts.
Frequency and integer status are associated with failure, but neither determines it; the
failing and working bands are interleaved. The last-block `p20` ring geometry is often
distorted at failing bands, and ring fit quality tracks retention across the tested
natural bands. Yet phase, advance, and target-phasor information remain linearly decodable
under held-out probes, and a fold-safe low-dimensional readout keeps high capacity at
failing bands. The full-waveform residual has no single signature: most failures are
gain-dominated, while b5, b6.5, and b13 are phase-dominated.

The forecast head remains locally responsive to fitted-ring directions, with band-dependent
gain, but bounded two-parameter calibration does not recover the rotation. Phase, advance,
and target information is already linearly decodable at `p5`, not only at the final block;
the legacy eight-band intervention is complete, the response is band-specific, and b6
is not diagonal. The appendix toy learns broad rotations on `{4,8}` but does not transfer
them across bands; it is a boundary condition for sparse-support training, not a TimesFM
replica. The defensible claim is descriptive:

1. A band-resolved behavioral failure on a minimal function class.
2. A controlled per-patch phase-advance stress test that separates rotation from copying
   at integer bands.
3. A dissociation between distorted geometry, high decodability, and failed forecasts,
   plus a residual taxonomy.

We describe structured, non-uniform, partial function-class generalization. We do not
claim a causal circuit, a repair, a readout-misalignment mechanism, training dynamics, or
that `p20` frequency coding transfers across held-out bands. The quadratic probe is a
negative control, not proof that nonlinear information is absent. Continuous intervention
response does not exclude band-specific lookup mappings. The cross-model census is a
replication, not a universality claim.

---

## 1. Aggregate evaluation hides structured failure

**Core citations**

- **GIFT-Eval (2410.10393)** covers 23 datasets and 177M points. It is the contrast case:
  broad real-series performance, no pure-tone stratum.
- **2606.18367** shows that aggregate MAE can hide large errors in transition regimes.
  This is the closest methodological ally for "the average hides the failure region".
- **2410.12360** studies OOD scaling laws; in-distribution gains need not improve OOD
  behavior.
- **2510.13654** documents leakage risks that inflate zero-shot scores.
- **2505.19397** shows that small input perturbations can change forecasts while aggregate
  accuracy changes little.
- **2510.16060** separates calibration from long-horizon deployment behavior.

**Position.** Aggregate scores and a controlled function class measure different objects.
A pure tone at a chosen band is a narrow stratum. Its failure is compatible with strong
aggregate performance. This motivates a designed probe; it is not a claim that benchmark
numbers are wrong.

---

## 2. Synthetic periodic failures are not new

**Core citations**

- **2501.00889** tests TSFMs on sums of sinusoids. TSFMs degrade when the context misses a
  full cycle, with more components, lower SNR, or lower sampling rate. It does not vary
  phase or analyze internal states.
- **2610.02058** SimpleTimeBench covers sine, sawtooth, chirp, and other primitives. It
  reports aggregate errors, not cycles-per-patch structure or phase.
- **2511.05619** reports worse performance on unseen coarse frequency bands and interprets
  this as frequency memorization. It does not test per-patch phase or internals.
- **2409.10840** and **2502.06037** study compositional reasoning over synthetic functions.
  They show that good aggregate error can coexist with degenerate outputs and that
  tokenization is a key design knob.
- **2608.14106** reports forecast collapse on low-predictability financial targets.

**Position.** The existence of a periodic or sinusoidal failure is known. The delta here
is resolution: a dense cycles-per-patch lattice, controlled phase advance, held-out
decoding, ring geometry, and exact residual composition. The paper should state this
narrower contribution.

---

## 3. Patching defines the frequency axis

**Core citations**

- **2510.19236** argues that patch size creates a temporal/frequency bias. Misalignment
  between motifs and patches can introduce aliasing. This is the main "just aliasing"
  objection.
- **2310.10688** TimesFM: decoder-only patched transformer, input patch 32, output patch
  128. The evaluated 32-sample target is the first quarter of the native output.
- **2403.07815** Chronos and the Chronos-Bolt model card.
- **`mistralai/Timestral-209M`** model card: input patch 32, long context.
- **2608.15767** TinyCast and **2602.17634** Reverso are useful examples of alternative
  forecasters. They are not presented as frequency-domain transformers.

**Position.** A simple low-pass or aliasing story predicts degradation with frequency.
The observed failures do not follow that order: b7 fails while the higher b8 works, and
b5 fails while b5.3 works. An aliasing proxy is an appendix control, not an established
mechanism. Horizon is always stated as 32 samples, not "one patch".

---

## 4. Internal geometry and interpretability

**Core citations**

- **2609.34316** is the strongest novelty threat. Across nine frozen TSFMs, target
  parameters are often accessible in the state while the forecast response is much
  smaller. Direct hidden-state edits can recover response. Our difference is the
  cycles-per-patch lattice, controlled `Δ`, ring geometry, and residual composition.
- **2511.15324** probes semantic concepts across layers. Spectral parameters are among the
  least linearly recoverable. This is a useful contrast with our strong phase decoding;
  the probe target and token state differ.
- **2602.01605** finds redundant attention heads and links some to mean-regression or
  seasonality bias. It motivates causal work but does not provide one here.
- **2607.00956** finds that component presence is easier to probe than dense timing,
  phase, amplitude, or frequency.
- **2605.06361** uses MDL probes on Chronos frequency representations.
- **2603.10071** uses SAEs on Chronos and reports a depth hierarchy.
- **2605.05151** finds stable sparse features in PatchTST but weak forecast effects under
  intervention.
- **2604.16428** studies non-stationarity in TSFM embeddings with controlled AR(1) data.
- **2409.12915** shows that latent steering can add periodicity or trend to forecasts.

**Position.** "Information is accessible but the output does not use it" is not new.
Our contribution is band-resolved: distorted `p20` rings, high integrated capacity and
held-out target decoding at failing bands, and heterogeneous residual composition. We do
not infer use from any of these measurements.

---

## 5. Function-class generalization and theory

A transformer can fit a training function class in at least two ways: learn an algorithm
that generalizes within the class, or memorize the observed support. Distinguishing them
requires held-out functions, controlled support, and preferably a mechanism that predicts
new behavior.

**Core citations**

- **2208.01066** Garg et al. test in-context learning on function classes and use the
  number of distinct training functions as a memorization control.
- **2310.16028** Zhou et al. study length generalization and explicit RASP programs.
- **2301.05217** Nanda et al. reverse-engineer modular addition. Probes alone are not a
  circuit explanation.
- **2212.07677** von Oswald et al. construct a gradient-descent interpretation of linear
  self-attention.
- **2505.14808** Kwon et al. relate OOD in-context generalization to task support.
- **2510.09776** shows a representational lower bound for linear-attention forecasting.
- **2606.03645** *The Shape of Addition* is the methodological template: state the
  geometry, derive a parameterized error law, then test it with an intervention.
- **2302.11055** Abbe et al. describe leap complexity and saddle-to-saddle learning. A
  product feature such as `cos(φ+Δ)` is a plausible source of delayed learning.

**Ring theory.** For a pure tone, the exact one-step predictor is
`x_{t+1} = 2cos(ω)x_t - x_{t-1}`. The predictive state is a point on a circle, and the
rotation is the restriction of the Koopman operator to a 2-D invariant subspace. A ring
is therefore natural for an exact finite-state predictor. This does not imply that a
trained network uses a ring, or that a ring alone gives the forecast map.

**Takens.** Delay embedding says a generic observation of a deterministic system can
identify its state. It is a sufficiency remark, not a mechanism and not a claim that the
model implements a delay embedding.

---

## 6. Probing methodology

**Core distinction.** Decodability, representation, and use are different claims. A probe
can succeed on information the model does not use. It can fail on information encoded
nonlinearly or in an unselected subspace.

**Core citations**

- **2102.12452** Belinkov, *Probing classifiers*.
- **2004.03061** Pimentel et al., information-theoretic probing.
- **2003.12298** Voita and Titov, MDL probing.
- **2006.00995** Elazar et al., amnesic probing and random-direction controls.
- **1909.03368** Hewitt and Liang, control tasks.
- **2510.09794** Huang and Chang, causality is not decodability.
- **2609.01048** Xun, lagged coupling: a probe can read a direction that steering cannot
  use.
- **2407.13765** Jin and Rinard, latent causal probing.
- **2609.02893** Yoo and Skapars, probe generalization as subspace selection.
- **2605.18537** Modell, manifold probes.

**Legacy probe boundaries.** The archived analysis uses `p0` and `p20` last-token
states. It tests phase, advance, target phasor, and frequency with fixed probe families
and held-out splits. Quadratic probing is worse than linear at all nine bands and is
reported as a negative control. The shared linear frequency probe does not transfer to a
held-out band. This is a probe-level result, not a claim that no transferable frequency
code exists. `decoding.py` captures `p5`, `p10`, and `p15` as well as `p0` and `p20`, and
computes an integer nonnatural target summary that removes `Delta=0`. The tokenizer output
is not linearly informative about advance or the true target; by `p5` both are strongly
decodable (advance `0.857`--`0.966`, target `0.652`--`0.950`), and `p20` is not higher. The
copy-controlled integer summary gives mean unweighted target `R^2` of `0.871` at `p5`,
`0.854` at `p10`, `0.849` at `p15`, and `0.813` at `p20` (`p0` is `-0.110`). Information
is therefore already present before the final block, but this does not locate where the
rotation is computed and is not unseen-advance generalization. The local `p20`
intervention/calibration analyses are in `2_representation`, with a legacy eight-band
intervention. Decodability is not model use; continuous intervention response does not
exclude band-specific lookup mappings.

---

## 7. Contribution and reviewer objections

**Contribution.** A band-resolved failure on a minimal function class; a controlled
phase-advance stress test that separates rotation from copying; and a descriptive anatomy
that separates distorted ring geometry, high decodability, local head responsiveness, and
heterogeneous waveform residuals. Controlled generative tasks serve as measurement
instruments that complement, not replace, benchmarks.

**What is not new.** TSFMs fail on synthetic periodic tasks (2501.00889, 2610.02058,
2409.10840, 2502.06037, 2608.14106); spectral shift matters (2511.05619); patching creates
design biases (2510.19236); accessibility can exceed response (2609.34316); aggregate
benchmarks can hide structured failures.

**Likely objections**

- *"This is aliasing."* A simple aliasing proxy does not predict the observed band set.
  The appendix test is a control, not a mechanism claim.
- *"This is spectral shift."* Prior work uses coarse bands and does not resolve the
  integer lattice, controlled phase advance, or the forecast path.
- *"Accessibility versus response is already known."* We do not claim that gap as new. We
  localize it by band and add ring geometry and residual composition.
- *"A probe null is not evidence."* We report both positive decoding and negative
  transfer, with shuffle controls, and do not turn either into a use claim.
- *"One model."* TimesFM 2.5 is the main model because a fixed checkpoint makes the
  internals well defined. Chronos-Bolt and Timestral are behavioral replications.

**Suggested framing.** "A strong TSFM generalizes with holes on simple pure-tone
continuation: some bands work, interleaved others fail, and the pattern is associated
with frequency and integer status without being determined by either. Its last-block rings
are distorted at failing bands, yet predictive statistics remain decodable and the head
stays locally responsive. The gap is not a simple loss of information; it is partial,
structured under-implementation of the learned function class."

---

## 8. Open questions

- What causes the band pattern: tokenizer aliasing, `p20` distortion, optimization, or
  training support?
- Why do decodable phase and target information fail to produce the correct forecast?
- Does the residual taxonomy correspond to distinct computations, or only to distinct
  waveform errors?
- Which computation produces the band-specific local intervention response?
- Does the toy's support boundary share a mechanism with TimesFM, beyond both being
  sparse-support effects?

These are future work. The current paper does not answer them causally; the local `p20`
intervention/calibration analyses are in `2_representation`, and the legacy eight-band
intervention is complete.

---

## 9. Repository conventions

- `docs/README.md` (this file) — related work and positioning.
- `docs/references.md` — bibliography notes.
- `docs/paper/` — archived workshop source (`AnonymousSubmission2027.tex`); the current draft is `docs/blog/README.md`,
  `references.bib`, and figures.
- `../README.md` — canonical manuscript, claims, figure map, and reproduce commands.
- `../experiments/README.md` — group order, build order, and conventions.
- `../.agents/PLAN.md` — experiment design and open items.
- `../src/gap/` — shared harness; `../experiments/` — numbered experiments.
