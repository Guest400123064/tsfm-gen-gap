# Time Series Foundation Models Struggle on Circle Maps

## Abstract

Time series foundation models achieve strong aggregate performance across diverse
real-world benchmarks, but aggregate evaluation can conceal structured failures on
elementary function classes. We study pure-tone continuation, a noiseless forecasting
task in which each target patch is an exact phase rotation of the previous patch. Using
TimesFM 2.5 as the main case study and Chronos-Bolt and Timestral as behavioral
replications, we find broad but incomplete generalization: successful and failing
frequencies are interleaved, and neither frequency nor integer status alone determines
the outcome. An exact waveform decomposition shows that failures have heterogeneous gain,
phase, and out-of-band signatures rather than a single residual phenotype. Internal
analysis reveals a correspondingly nuanced picture. Final-block phase rings are often
distorted at failing bands, yet target information remains linearly decodable across
multiple layers and after removing integer-band copy cases. Direct perturbations
establish local causal responses to radial and tangential state directions, but their
gains and cross terms vary by band. These results characterize a structured
function-class gap rather than a binary absence of generalization or information. We do
not identify a repair or causal circuit. Instead, we demonstrate how controlled
generative tasks can resolve failure modes that remain invisible under aggregate scores.

## 1. Introduction

Time series foundation models are designed to transfer across domains without
task-specific training. Their development is driven largely by aggregate performance on
broad real-world benchmarks. Such evaluation is essential for measuring practical utility,
but it averages over heterogeneous series and regimes. A model can therefore perform well
overall while failing systematically on a narrowly defined function class.

We investigate this possibility through a deliberately elementary task: continuation of
a pure sinusoid. The signal is noiseless and stationary, and its future is determined by
frequency and phase. For a patched forecaster, next-patch prediction reduces to a phase
rotation. This task provides an exact oracle, independently controllable sufficient
statistics, and a direct connection between waveform errors and internal geometry. It is
thus useful not as a representative real-world benchmark, but as a measurement
instrument for function-class generalization.

Our starting observation is that strong time series foundation models do not fully solve
this task. TimesFM 2.5, Chronos-Bolt, and Timestral exhibit substantial failures on
pure-tone continuation. We focus on TimesFM 2.5 for internal analysis because a fixed
checkpoint provides a well-defined forecast path. The cross-model results establish that
the behavioral phenomenon is not unique to one checkpoint; they are not a controlled
comparison of architectures or training procedures.

The central finding is not simply that generalization fails. It is that generalization is
structured and incomplete. TimesFM succeeds at many frequencies, including frequencies
adjacent to failures. The resulting errors differ qualitatively across bands and phase
advances. Internal states retain predictive information even when their low-dimensional
phase geometry is distorted and the forecast is inaccurate. Finally, direct state edits
can change the forecast in the expected directions, but the local response is not
consistent across bands.

This sequence motivates four questions. First, where does the model fail within the
rotation family? Second, what kinds of waveform errors constitute the failure? Third,
what phase and target information remain in the internal state? Fourth, does the forecast
head causally respond to the corresponding representational directions? Answering these
questions turns an aggregate negative result into a band-resolved diagnostic account.

Our contributions are:

1. A dense behavioral map of pure-tone continuation and controlled phase advancement,
   revealing broad but incomplete generalization with no sufficient frequency or integer
   status explanation.
2. An exact residual decomposition separating gain, phase, in-band remainder, and
   out-of-band error, demonstrating heterogeneous failure phenotypes.
3. A representation analysis connecting forecast failure to distorted phase geometry
   while showing that geometric distortion and information availability are distinct.
4. Multi-layer probing with explicit copy controls and direct local interventions that
   distinguish decodability from causal response without conflating either with a repair.

More generally, our results argue for complementing aggregate benchmarks with small,
fully controlled function classes. The contribution is a characterization of the
generalization gap, not a training-mechanism claim or a fix.

## 2. Pure-Tone Forecasting as a Controlled Function Class

### 2.1 Patch-relative frequency and phase advancement

Patch-based forecasting models perform computations at patch boundaries, making cycles
per patch a natural frequency coordinate. Let `b` denote this band and let each patch
contain 32 samples. For patch index `j` and within-patch time `τ`, we generate

```text
x_j(τ) = sqrt(2) cos(2πbτ/32 + φ0 + jΔ),    j = 0, ..., 15,
```

where `φ0` is an initial phase and `Δ` is the phase advance between patches. The context
contains 16 patches, or 512 samples, and the target is the following 32-sample patch.
Natural continuation uses

```text
Δ = 2πb  (mod 2π).
```

Let `z_j` denote the target-band harmonic phasor of patch `j`. The exact next-patch target
is then

```text
z_{j+1} = exp(iΔ) z_j.
```

The sufficient statistics for this function class are therefore `(b, φj, Δ)`. This
formulation makes pure-tone forecasting a context-conditioned rotation task rather than
an unstructured curve-fitting problem.

An exact symbolic predictor can be constructed from two patches. Given cosine/sine
projections `z_{j-1}` and `z_j` at the true band, the phase advance is `arg(z_j/z_{j-1})`
and the predicted next phasor is

```text
ẑ_{j+1} = (z_j / z_{j-1}) z_j.
```

For integer bands, the relevant projection is a DFT coefficient. For fractional bands, a
least-squares harmonic projection is required because a single DFT bin does not exactly
represent the patch. If necessary, the band can be selected from a candidate set by
projection energy. The oracle therefore remains exact on the noiseless task without
training.

### 2.2 Natural continuation and the copy confound

Natural continuation alone cannot fully characterize rotation behavior. At integer bands,
the natural advance is a multiple of `2π`, so every patch is identical to its predecessor.
A correct forecast can consequently be produced by copying the last input patch without
estimating frequency or applying a phase rotation.

We therefore vary `Δ` independently of `b`. Controlled stimuli retain the same harmonic
form but use advances spanning the full circle. At integer bands, non-zero advances
provide targets that cannot be solved by copy. At fractional bands, controlled advances
separate the current signal frequency from the requested phase transformation. These
controls are essential for distinguishing input retention, target information, and
rotation behavior.

The discovery experiment evaluates TimesFM 2.5 on 141 one-decimal bands from 1.0 to 15.0,
20 advances `0, 0.1π, ..., 1.9π`, and 16 uniformly spaced initial phases. Context and
horizon are fixed to 512 and 32 samples, with seed 0. A separate census evaluates TimesFM
2.5, Chronos-Bolt, and Timestral on 19 analysis bands and 16 phases. Timestral uses a
longer context, so this census is behavioral replication rather than an architecture-controlled comparison.

All downstream analyses share the same 19 bands: every integer from 1 through 15 plus the
fixed near-integer contrasts 4.5, 5.3, 6.5, and 10.3. These contrasts distinguish integer
status from local frequency effects. The full grid contains 16 phases and 20 advances;
no outcome-based subset is used for fitting or evaluation.

### 2.3 Behavioral failures are structured but not binary

We use two complementary target-band statistics. Energy retention is

```text
r = |ẑ|² / |z|²,
```

and phasor error is

```text
Δk = |ẑ/z - 1|,
```

which combines gain and phase error. Both are averaged over phases within each cell. We
also retain normalized full-waveform MSE for the residual analysis.

At natural advance, 99 of 141 cells have `r ≥ 0.5`, while 59 satisfy both `r ≥ 0.5` and
`Δk ≤ 0.2`. Changing the phasor threshold to 0.1 or 0.3 changes the joint count to 36 or
87, respectively. These thresholds are descriptive and should not be interpreted as a
natural success boundary.

The spatial pattern is more informative than any single count. Band index is associated
with retention and phasor error, but the relationship is not monotone. Fractional bands
pass the retention cut in 93 of 126 cases, compared with 6 of 15 integer bands, yet
integer status is not a sufficient explanation. Band 5 fails while band 5.3 succeeds;
band 7 fails while band 8 succeeds. Such adjacent contrasts rule out explanations based
only on a global frequency cutoff or integer membership.

The behavioral result is therefore neither universal success nor universal failure. The
model implements substantial portions of the rotation family but leaves structured holes
within it.

### 2.4 Residual decomposition reveals heterogeneous failures

We next characterize the failed forecasts without assuming a single error mechanism. For
prediction `ŷ` and target `y`, exact least-squares projection onto the target-band
cosine/sine basis gives phasors `ẑ` and `z`. Define

```text
khat = ẑ/z,    g = |khat|,    ψ = arg(khat).
```

After normalization by target energy, total waveform error decomposes as

```text
E_total = E_in + E_out,
E_in    = E_gain + E_phase + E_aniso,
```

where

```text
E_gain  = (g - 1)²,
E_phase = 2g(1 - cos ψ).
```

`E_out` is the out-of-band component, and `E_aniso` is the signed in-band remainder
`E_in - E_gain - E_phase`. The latter is not a non-negative energy. This distinction is
particularly relevant for fractional bands, where rectangular-window leakage makes the
target-band subspace an incomplete description of the full waveform.

Natural and controlled-advance evaluations use the same 19 bands, 16 phases, and 20
advances. A last-input-patch copy predictor passes through the identical projection and
normalization. Every decomposed cell is checked against the corresponding behavioral
artifact within `1e-5`.

The residuals do not share one dominant phenotype. At band 5, total error is 2.070, with
substantial gain, phase, and out-of-band components; phase error is the largest. At band
7, total error is 0.674 and gain error dominates. Across the controlled grid, the mixture
varies with both band and advance. Model error is below copy error in 307 of 380
controlled cells, showing that controlled behavior is not generally reducible to input
repetition.

This decomposition has two consequences. First, a single waveform-level correction is
unlikely to explain or repair all failures. Second, target-band calibration and full
waveform accuracy are not equivalent: changing `ẑ` can reduce gain or phase error but
cannot remove `E_out` within that subspace. A causal account must therefore explain more
than a single aggregate MSE or target-band coefficient.

## 3. Internal Geometry, Information, and Local Response

### 3.1 Harmonic rings provide a geometry to test

The residual analysis establishes what the forecast gets wrong but not what happens to
the predictive state. A pure tone admits an exact two-dimensional harmonic
representation: varying phase traces a circle in a cosine/sine plane. A trained network
need not adopt this geometry, but its presence provides a concrete hypothesis about how
phase could be represented.

We denote tokenizer output by `p0` and transformer block `N` by `pN`, using last-token
states unless otherwise specified. For dense geometry analysis, we scan 150 bands from
0.1 to 15.0 with 16 phases. At each band, three landmark phases—0, 4, and 8—determine the
expected harmonic plane. The remaining phases evaluate the fit. This landmark
construction tests a pre-specified `S¹` geometry rather than relying on an unrestricted
manifold fit.

At `p0`, the phase rings are consistently accurate, with median `R²` 0.995 and minimum
0.968. Final-block `p20` rings remain accurate on average but are less uniform, with
median `R²` 0.954 and minimum -1.241. Across the shared analysis bands, ring fit and
natural retention have Spearman correlation `ρ = 0.907`. Different bands occupy different
planes, although adjacent planes are not perfectly orthogonal.

These measurements concern frequency and phase geometry. The ring radius describes the
scale of each state trajectory, but all current stimuli have unit power. They therefore
do not establish an amplitude code or how radius responds to changes in signal power.

### 3.2 Geometric distortion does not imply information loss

Ring quality alone is not a sufficient measure of representational capacity. We compare
the landmark plane with PCA2 and PCA4 target-phasor probes, fitting PCA and regression
without held-out phases. At bands 5 and 7, final-block ring fits are 0.386 and 0.221,
whereas PCA4 target `R²` reaches 0.998 and 0.955. Thus, a distorted two-dimensional ring
can coexist with highly recoverable target information in a slightly larger subspace.

This result changes the interpretation of the geometry failure. The issue is not simply
whether a circle is visually or statistically intact. It is how the required information
is distributed across dimensions and whether the forecast path can use it.

### 3.3 Controlled probing tests which information remains

We evaluate linear target, phase, advance, and frequency probes on last-token states from
`p0`, `p5`, `p10`, `p15`, and `p20`. The deployed reversible-normalization path is used
throughout. Each target requires a distinct split and interpretation:

| Probe target | Held-out data | Interpretation |
|---|---|---|
| Actual last-patch phase | One wrapped phase | Phase availability |
| Phase advance | One advance within band | Dense local advance interpolation |
| True next-window phasor | One advance within band | Target information beyond input state |
| Integer-band target with `Δ=0` removed | One of 19 non-copy advances | Target information not reducible to copy |
| Band identity | Initial phase or entire band | Frequency coding and cross-band transfer |

Advance folds retain neighboring advances and therefore do not test sparse-grid or
out-of-range extrapolation. Phase folds use the wrapped actual last-patch phase rather
than the initial phase label. All probes include mean and fixed-seed target-shuffle
controls. Scaling, PCA where applicable, and ridge regression are fit on training rows,
with grouped inner selection of the regularization strength.

Across all 19 bands, `p20` target `R²` ranges from 0.469 to 0.953, while advance decoding
ranges from -0.059 to 0.911. At `p5`, target and advance decoding range from 0.349 to
0.966 and from 0.830 to 0.980, respectively. Predictive information is therefore not
created only at final readout. However, these measurements do not identify where the
rotation itself is computed.

On integer bands, excluding `Δ=0` leaves mean target `R²` of 0.861 at `p5` and 0.783 at
`p20`. The copy control thus does not eliminate target decodability. A shared frequency
probe transfers poorly from `p0` but substantially better from `p20`, although neither
result identifies a universal frequency code.

Taken together, geometry and decoding distinguish three quantities: the regularity of the
state manifold, the information available to an external probe, and the accuracy of the
forecast. They are related but not interchangeable. In particular, decodability alone
does not establish model use.

### 3.4 Local interventions test causal response, not a repair

To test whether forecast computation responds to the identified geometry, we perturb the
final-block last token along radial and tangential directions derived from each band's
fitted ring. We then rerun the deployed head and measure target-band gain and phase
responses. Every analysis band is tested at magnitudes `ε = {0.01, 0.05, 0.1}` times the
ring radius. Random in-plane, random full-state, and plane-normal directions provide
controls. Baseline and zero-hook paths must exactly match the unmodified forecast.

At working bands 4, 5.3, and 8, the response is nearly diagonal and approximately unit
scale: radial edits primarily affect gain and tangential edits affect phase. Failing
bands do not share one response. At band 6, radial and tangent gains are compressed to
0.375 and 0.330, with a tangent-to-phase response of 0.302. Band 14 exhibits substantial
cross terms, and band 15 has a tangent-to-phase response of -1.593. Random controls have
absolute mean responses no larger than 0.089, and all deployment-path checks match
exactly.

These results establish local causal sensitivity to state directions. They also rule out
a single band-independent readout calibration as an adequate description of the observed
responses. However, they do not identify a circuit, exclude band-specific lookup
mappings, or demonstrate that a global rotation operation is implemented. Nor do they
constitute a repair: a local response measured at one band need not transfer to another,
and target-band corrections cannot address out-of-band residual energy by themselves.

The resulting picture is therefore not that predictive directions are absent or entirely
ignored. It is that the mapping from retained information to forecast behavior varies
across the function class.

## 4. Related Work

Prior evaluation studies have shown that time series foundation models can fail on
synthetic periodic signals and that aggregate zero-shot performance can conceal specific
blind spots. Work on broad failure taxonomies and zero-shot blind spots is complementary
to ours: it catalogs failure across multiple settings, whereas we isolate one minimal
function class and resolve the boundary of generalization at band, phase, and advance
level.

Work on patching and spectral bias motivates controlling cycles per patch and rectangular
window leakage. Our aliasing controls do not support a simple leakage proxy as a
sufficient explanation of the observed band set. We therefore treat patching as part of
the task formalization rather than as an established causal account.

Interpretability research has repeatedly distinguished information accessibility from
causal use, including in time series models. Our contribution is not to introduce this
distinction. It is to instantiate it within a task with exact sufficient statistics and
to connect residual composition, phase geometry, multi-layer decoding, and local response
on the same controlled grid. Ring geometry supplies an additional measurement beyond
probe accuracy, while interventions test a specific local response rather than claiming
a complete mechanism.

## 5. Discussion and Conclusion

We studied an elementary forecasting function class in which the target is an exact
phase rotation. A strong time series foundation model succeeds across much of this class
but fails at structured subsets of frequencies and advances. The failures are
heterogeneous at the waveform level, and their internal signatures resist a single
missing-information explanation. Distorted phase geometry coexists with decodable target
information, while local causal responses remain band dependent.

We interpret these findings as **generalization with holes**. This description is more
precise than a binary claim that a model has or has not learned sinusoidal forecasting.
The model retains substantial task-relevant structure, but that structure does not
compose into a uniformly correct forecasting function.

The absence of a repair delimits the result rather than completing a mechanism story.
Our diagnostic chain nevertheless provides actionable measurements: performance maps
instead of only averages, residual phenotypes instead of only MSE, and separate tests of
geometry, information availability, and causal response. Each measurement is possible
because the data-generating process and oracle are known.

Controlled generative tasks should therefore complement, not replace, real-world
benchmarks. Benchmarks measure practical performance across heterogeneous data;
controlled tasks expose local generalization structure and support targeted negative
controls. Combining the two may help identify which training distributions,
architectures, or objectives produce robust function-class generalization rather than
isolated successes.

## Limitations

This study evaluates a deliberately narrow function class and does not claim that
pure-tone errors dominate real-world forecast quality. TimesFM 2.5 is the main internal
case study. Chronos-Bolt and Timestral provide behavioral replication, but differences in
deployment context preclude a controlled architecture comparison.

Probe conclusions are restricted to the tested states, targets, model path, and splits.
Leave-one-advance-out decoding measures dense local interpolation, not out-of-range
extrapolation. Linear probes do not exhaust possible nonlinear codes, and successful
decoding does not establish use. Interventions are local edits at the final block and do
not identify upstream computation or training causes.

The residual taxonomy describes waveform errors rather than necessarily distinct
computations. Current stimuli have fixed amplitude, so amplitude encoding and radial
responses to input-power changes remain untested. A complete calibration experiment must
also account for out-of-band error rather than evaluating only target-band gain and
phase.

Finally, a three-seed toy transformer trained on bands `{4,8}` with broad random advances
learns controlled rotations at its training bands but does not transfer forecasts or
target decoding to held-out bands. This provides a minimal sparse-support reproduction,
not evidence about TimesFM's training distribution or mechanism.
