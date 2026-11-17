# Time Series Foundation Models Struggle on Circle Rotations

## Abstract

Despite their strong aggregate scores, time series foundation models can fail on
elementary function classes: on noiseless pure-tone continuation, all three models we
test have failing frequencies. Per-frequency, phase-averaged natural NMSE spans 7e-5--2.07 for
TimesFM 2.5, 0.002--1.19 for Chronos-Bolt, and 1.5e-5--0.98 for Timestral; successes and
failures are interleaved. The same forecast-only complex response is measurable in all
three models, with different shapes; we focus internally on TimesFM. Its input
representation preserves phase,
and linear probes recover the target phase across held-out frequencies, so the failure is
not missing information. At failing frequencies, the model often tracks phase but applies
the wrong frequency-specific scale and rotation to the whole forecast: at six of eleven
failing bands, one fitted scale-and-rotation factor removes 79--97% of held-out in-band
error; one band is partial and four collapse. No shared correction exists. These results
motivate per-frequency calibration diagnostics and broader frequency coverage, not just
aggregate NMSE; we identify no repair or circuit.

## 1. Introduction

Zero-shot forecasting has made time series foundation models (TSFMs) attractive across
applications, and strong benchmark averages are often read as broad generalization. Yet
an average can conceal a structured failure on a narrow function class. We study one such
class: continuing a noiseless sinusoidal wave. Each target patch is an exact phase
rotation of the previous patch, so the target is known exactly while the model must infer
the band, the current phase, and the rotation from context.

Using TimesFM 2.5 as the main case study, with Chronos-Bolt and Timestral as behavioral
replications, we find broad but incomplete generalization: failures are interleaved across
frequency rather than following a cutoff. We trace this boundary through four diagnostic
steps on TimesFM 2.5. First, tokenizer (`p0`) phase rings are near-exact at every natural
band, so the input is not the bottleneck. Second, final-block (`p20`) ring quality is
polarized: near-exact on working bands and severely distorted on failing bands, and it is
strongly associated with NMSE. Third, a phasor reader recovers the target phase within
each band; a coarse reader trained across other bands still beats the model's in-band
error at every failing band, but not at working bands where the model is more precise.
Fourth, at most failing bands one complex band-level factor removes 79--97% of held-out
in-band error, while four bands collapse; no shared correction exists.

The resulting picture is narrower than either “the model generalizes” or “the model lacks
the information.” The failure is a band-level state-to-forecast miscalibration: phase is
tracked, but the band-level gain and offset are wrong, and four bands collapse. We do not
identify the layer where it enters, propose a repair, or claim a universal TSFM mechanism. Controlled phase advances are used as an
out-of-distribution diagnostic, not as a second natural benchmark; internal results are
scoped to one checkpoint. The contribution is a diagnostic chain that connects behavior,
geometry, recoverable information, and local use on the same exact task.

## 2. Controlled Rotation Task

We use a pure tone with patch-relative band `b`, initial phase `φ0`, and per-patch phase
advance `Δ`:

```text
x_j(τ) = sqrt(2) cos(2π b τ / 32 + φ0 + j Δ),  j = 0..15, τ = 0..31.
```

The context contains 16 patches (512 samples); the target is the next patch (32 samples).
Natural continuation uses `Δ = 2πb (mod 2π)`. At integer `b`, natural continuation is
exactly the copy task (`Δ=0`); at fractional `b`, it is a genuine rotation. We also
evaluate a controlled grid of advances as an out-of-distribution stress test. Exact
per-patch jumps can create discontinuities at patch boundaries, so these cells diagnose
the role of advance and are not the primary natural benchmark.

For this class, `b`, the phase of the most recent patch, and `Δ` are sufficient statistics.
We use a task-aware analytical reference that estimates `b` and `Δ` from the observed
context, projects the final patch at the estimated band, and applies the rotation. It sees
only the context and is deliberately matched to the task; it is a privileged reference,
not a neutral model. Details, including the patch-relative normalization, are in
Appendix A. We report NMSE over the 32 target samples, averaged over 16 initial phases:

$$
\mathrm{NMSE}=\frac{\operatorname{mean}\left((\hat y-y)^2\right)}
{\operatorname{mean}\left(y^2\right)}.
$$

## 3. Behavioral Evaluation

### 3.1 Setup

We evaluate TimesFM 2.5, Chronos-Bolt, and Timestral on 60 bands from 0.25 to 15.0 with
spacing 0.25, 20 advances from 0 to $1.9\pi$ with spacing $0.1\pi$, and 16 uniformly spaced
initial phases. Each model sees 19,200 contexts; context and horizon are 512 and 32. All
models use the same 512-sample context, and inference details are in Appendix B.1.

### 3.2 Results

Figure 1 shows the natural-continuation NMSE for TimesFM 2.5. Failures are non-monotone:
band 7 is poor while band 8 is accurate. Table 1 summarizes natural and controlled
subsets. Controlled rows are OOD diagnostics, not equivalent benchmarks.

![Figure 1](../../experiments/0_failure/figs/teaser.png)

**Figure 1: Natural continuation exposes non-monotone failures.** (a) TimesFM 2.5 NMSE
under natural continuation; logarithmic vertical axis. (b,c) Forecasts at b7 and b8 with
phase zero; grey is the analytic target, orange the model.

| corpus | TimesFM 2.5 | Chronos-Bolt | Timestral-209M | Task-aware ref. |
|---|---:|---:|---:|---:|
| Fractional natural | 0.160 | 0.717 | 0.002 | 0.000 |
| Integer natural (copy) | 0.655 | 0.628 | 0.215 | 0.000 |
| Full grid (natural + controlled) | 0.701 | 0.878 | 0.136 | 0.000 |
| Integer controlled (OOD diagnostic) | 0.683 | 0.889 | 0.061 | 0.000 |

**Table 1: Mean NMSE by corpus.** Controlled rows are out-of-distribution diagnostics.
The task-aware reference is privileged, not a neutral baseline; its NMSE is at machine
precision on this noiseless class.

No model solves the full grid, and the ordering is not uniform across subsets. On
fractional natural cells the means are 0.16, 0.72, and 0.002; on integer copy cells they
are 0.66, 0.63, and 0.21. These cross-model numbers are behavioral replications only; we do
not interpret them as architecture or training comparisons. The full controlled heatmap
is in Appendix B.2. An exact residual decomposition is in Appendix C; among the 11 natural
failures, gain dominates at 7 bands and phase at 4, and out-of-band error never dominates.

## 4. From Behavior to Mechanism

We now restrict the internal analysis to TimesFM 2.5 and ask whether the model fails to
represent band and phase, or represents them and fails to forecast from them.

### 4.1 The input ring is intact

A pure tone has an exact two-dimensional phase representation. At each natural band, we fit

$$
h(\phi)=c+a\cos\phi+b\sin\phi
$$

on the eight even phases and evaluate on the eight odd phases. At `p0`, held-out $R^2$ is
0.994--0.9996; a p0 within-band reader using the same split also beats the model's in-band
error on 60/60 bands. The input path is therefore not the bottleneck for this task.

At `p20`, ring $R^2$ ranges from 0.384 to 0.999. Average quality declines with depth, but
the trend is not monotone: the p20 median (0.975) is slightly above p15 (0.964), and p20 is
better than p15 on 37/60 bands. The useful description is polarization: p20 is near-exact
on working bands and severely distorted on failing bands. Across the 60 natural bands,
p20 ring $R^2$ and NMSE have Spearman correlation

$$
\rho=-0.820,\qquad 95\%\ \text{block-bootstrap CI }[-0.891,-0.660].
$$

This is a descriptive association, not a causal claim.

### 4.2 Ring distortion is mostly a symptom

The ring correlation does not mean the distortion is what the head consumes. We test the
off-ring component directly: fit `c+a cos φ+b sin φ` on all 16 phases, replace each p20
state by its fitted value at its own phase, and rerun the deployed head. Natural mean NMSE
moves from 0.284 to 0.279; the largest failing-band improvement is only 0.024. A random
removal with the same per-state norm moves mean NMSE to 0.329, roughly nine times the mean
change in the opposite direction. The median removed component is 0.144 of the ring radius.

The head therefore responds to state edits of this size, but the off-ring distortion lies
mostly in directions it barely reads. Ring $R^2$ tracks failure as a symptom; removing the
distortion does not repair the forecast. The remaining error is on the ring, not off it
(Appendix E).

### 4.3 The information is present, but the shared code is coarse

At `p20`, readers are trained on even phases and tested on odd phases. The reader predicts
the target phasor $\hat z$, and we synthesize

$$
\hat y(\tau)=\Re\left[\hat z\,e^{i2\pi b\tau/32}\right].
$$

A probe synthesized in the target band has zero out-of-band error by construction, while
model NMSE includes out-of-band leakage; we therefore compare reader NMSE with model
in-band error `E_in`. The best of ring/PCA2/PCA4 beats `E_in` on 60/60 bands. The
individual readers do not: ring and PCA2 each fail at b=1 (59/60), where PCA4 wins by a
negligible margin under matched phases. These are upper bounds because each reader is
trained per band.

To test sharing, one ridge reader is pooled across bands and tested on contiguous blocks
of 10 held-out bands. Overall it beats the model on 17/60 bands, but that aggregate mixes
regimes. On the 11 failing natural bands it wins 11/11 (median NMSE 0.330 vs model `E_in`
0.849; shuffle control 1.012). On the 24 working bands (model NMSE < 0.05) it wins 0/24
(0.576 vs 0.013). A coarse shared linear phase code therefore exists; the model is simply
more precise where it succeeds. The reader uses the known band `b` for synthesis, so this
is a shared phase/amplitude code, not a band-free decoder (Figure 2c).

### 4.4 Most failures are a band-level complex miscalibration

The missing measurement is the state-to-forecast map itself. For each failing natural band,
we project forecast and target onto the target band, fit one complex ratio on the eight
even phases,

$$
\kappa=\frac{\sum_{\text{even}} z^*\hat z}{\sum_{\text{even}}|z|^2},
$$

and apply $\hat z/\kappa$ to the odd phases. A constant $\kappa$ is a band-level gain and
phase offset; if it explains the held-out in-band error, the model tracks phase but is
miscalibrated.

Six of the eleven failing bands are of this form: one $\kappa$ removes 79--97% of the
held-out in-band error (median 90%). Their gains span 0.08--0.62 and their phase offsets
span $-66^\circ$ to $143^\circ$, with phase spread across even phases at most about $10^\circ$.
One band (b11) is partial (75% reduction, $18^\circ$ spread). Four bands (b6, b13.5, b14,
b15) collapse: gains are at most 0.29 and phase spread reaches 25--64$^\circ$; a single
complex factor does not recover them. The full table is in Appendix C.2.

This explains the earlier signatures. A constant $\kappa$ is consistent with near-unit
local intervention responses (19/20 bands; b15 is the outlier), because a small edit still
moves gain and phase at unit rate. It is also consistent with the residual mix in Appendix
C: gain and phase are the magnitude and angle of the same per-band factor. The factors are
not shared: their gains and offsets vary by band, so no single correction works across
bands.

The same forecast-only diagnostic can be run on all three models. Their curves are
qualitatively different (Figure C1): Chronos-Bolt is low-pass with attenuation above
roughly b10, TimesFM has scattered notches, and Timestral is mostly flat with a few
notches. The single-factor description fits the calibration bands, not the collapse bands;
we do not claim that one number explains every failure.

The κ test uses true band and phase labels and corrects only the in-band component; it is a
diagnostic, not a repair. It also cannot distinguish a distorted ring placement from a
wrong head mapping, so we describe the result as a property of the band-level
state-to-forecast map, not as a layer localization.

**Summary.** At most failing bands, TimesFM tracks phase but applies the wrong band-level
complex gain. Six bands are calibration failures, one is partial, and four collapse. No
shared correction exists across bands. Ring distortion is mostly a symptom in directions
the head barely reads, not the missing piece.

## 5. Related Work

Prior evaluation studies show that TSFMs can fail on synthetic periodic signals and that
aggregate zero-shot performance can conceal blind spots. Broad failure taxonomies are
complementary: they catalog failures across settings, whereas we isolate one function
class and resolve its boundary at band, phase, and advance level. Work on patching and
spectral bias motivates controlling cycles per patch; our aliasing controls do not support
a simple leakage proxy as a sufficient explanation.

Interpretability research has repeatedly distinguished information accessibility from
causal use. We do not introduce this distinction. We instantiate it on a task with exact
sufficient statistics, then add a held-out-band reader and a state-level format edit. Ring
geometry supplies a measurement beyond probe accuracy; the intervention tests local
response rather than a complete mechanism.

## 6. Discussion and Conclusion

We studied a minimal rotation family on which TimesFM 2.5 succeeds across much of the
class but fails at structured bands. The failure is not missing input or missing
information: p0 rings and a p0 reader are intact, and a coarse shared reader beats the
model at every failing band. It is also not a locally disconnected head: ring-direction
edits are near unit at 19/20 bands. The distinguishing signal is a band-level complex miscalibration: at six failing bands
one gain/phase factor removes 79--97% of held-out in-band error, while four bands collapse.
Ring distortion tracks failure but is mostly in directions the head ignores.

We describe this as a band-level state-to-forecast miscalibration. It is compatible with
the residual structure in Appendix C, where gain or phase error dominates every natural
failure, and with the mix of constant gain and collapsed phase across bands. It does not
identify a layer, a circuit, or a repair. Controlled tasks such as this complement
real-world benchmarks by exposing local generalization structure and supporting targeted
negative controls.

## Limitations

This study uses one function class and one checkpoint for the internal analysis. We do not
establish that the geometry, reader, or intervention results generalize to other TSFMs,
architectures, or training recipes. The controlled $\Delta$ grid is an out-of-distribution
diagnostic; cross-model behavior in Table 1 is descriptive only.

Within-band readers are trained per band and are upper bounds. The pooled reader is one
linear, non-band-conditioned readout with contiguous held-out blocks; it reveals a coarse
shared code but does not exhaust nonlinear or band-conditioned codes. It uses the known
band `b` for synthesis, and successful decoding does not establish model use.

Interventions are local derivatives at the final block. Most responses are near unit, but
b15 is a counterexample; the intervention does not identify upstream computation or
exclude band-specific lookup mappings. The κ diagnostic uses true band and phase labels,
corrects only the in-band component, and cannot separate ring placement from the head's
mapping. Off-ring filtering is a diagnostic edit with a small effect, not a repair.
Current stimuli have fixed amplitude, so amplitude encoding and radial responses to
input-power changes remain untested.

Finally, a three-seed toy transformer trained on bands `{4,8}` learns controlled rotations
at its training bands but does not transfer forecasts or target decoding to held-out
bands. This is a sparse-support reproduction, not evidence about TimesFM's training
distribution or mechanism.

## Appendix A: Formal details and task-aware reference

### A.1 Patch-relative frequency and phase advance

Let `f` be frequency in cycles per sample and let `P = 32`. The patch-relative band is
`b = P f`. For a continuous tone,

```text
x(t) = A cos(2π f t + φ0) = A cos(2π b t / P + φ0).
```

At patch boundaries `t=jP`, the phase is `φ0 + 2πjb`; the per-patch advance is
`Δ = 2πb (mod 2π)`. Integer `b` gives `Δ=0`, so natural continuation is copy; fractional
`b` gives a genuine rotation. Our controlled sweep varies `Δ` at fixed `b`; at integer
`b`, non-zero advances break copy; at fractional `b`, they separate the within-patch
frequency from the requested rotation. This is why the main text uses `b` cycles per patch
rather than `f` cycles per sample.

A length-32 patch at fractional `b` is not periodic, so cosine/sine projections at
neighboring frequencies are not orthogonal. We use a least-squares projection onto the
cosine/sine basis at a candidate `b`; the fit is exact when the candidate equals the signal
band. At integer `b` this reduces to the orthogonal harmonic projection. The phase-ratio
reference follows from `z_{j+1}=exp(iΔ)z_j`.

### A.2 Task-aware reference

The reference estimates the band from the context, projects the final patches at that
band, estimates the per-patch advance from their phasors, and applies the rotation
`z_{T+1}=exp(iΔ) z_T`. It receives neither `b` nor `Δ`. It is deliberately task-aware: it
knows the noiseless single-tone family, so it measures what an explicit program with the
correct structural prior achieves, not a neutral model capability.

The reference is minimal at the level of sufficient statistics, but not claimed to be
unique or computationally minimal. Recurrence, direct regression, or lookup can be
observationally equivalent on this class, and a TSFM may implement a broader computation.
We do not claim that the model represents or decodes `b` or `Δ`, and we do not identify a
circuit.

## Appendix B: Inference, controlled grid, and cross-model heatmaps

### B.1 Inference protocol

All models receive the same 512-sample noiseless context and return a 32-step median
forecast: TimesFM 2.5 uses its point forecast, Chronos-Bolt the 0.5 quantile, and
Timestral its median output. No covariates, clipping, rounding, or differencing is
applied. Chronos-Bolt and Timestral use 512 samples rather than their longer native
contexts. Batch size is 64; other defaults are unchanged. The reference searches the 60
candidate bands and estimates `Δ` from patch phasors; the true values are never supplied.

### B.2 Controlled grid and cross-model heatmaps

![Figure B1](../../experiments/0_failure/figs/heatmap.png)

**Figure B1: Controlled band–advance stress test in TimesFM 2.5.** log10 NMSE over 60
bands and 20 advances. White points mark natural continuation. Nonnatural cells are an
out-of-distribution diagnostic, not the primary natural benchmark.

![Figure B2](../../experiments/0_failure/figs/appendix_heatmaps.png)

**Figure B2: Cross-model controlled heatmaps.** log10 NMSE for Chronos-Bolt and
Timestral-209M on the same grid. These are behavioral replications, not controlled
architecture comparisons.

## Appendix C: Error decomposition

Let $H=32$ be the target-window length and $L=32$ the patch size. For a fixed band $b$,
define the harmonic basis

$$
\phi_b(t)=
\begin{bmatrix}
\cos(2\pi b t/L)\\
\sin(2\pi b t/L)
\end{bmatrix},
\qquad t=0,\ldots,H-1,
$$

and collect it in $\Phi\in\mathbb{R}^{H\times 2}$. The target is a pure tone, so
$y=\Phi c$ for some coefficient vector $c$. The orthogonal projection onto this subspace,
and its Gram matrix, are

$$
G=\Phi^\top\Phi,
\qquad
P=\Phi G^{-1}\Phi^\top.
$$

The forecast $\hat y$ need not lie in the subspace. Write $\hat c=\Phi^\dagger\hat y$ and
$\hat y=P\hat y+(I-P)\hat y$. Since $Py=y$ and $(I-P)\hat y\perp P\hat y$,

$$
\begin{aligned}
E_{\mathrm{total}}
&=\frac{\lVert\hat y-y\rVert^2}{\lVert y\rVert^2}\\
&=\frac{\lVert P\hat y-y\rVert^2}{\lVert y\rVert^2}
 +\frac{\lVert(I-P)\hat y\rVert^2}{\lVert y\rVert^2}\\
&=E_{\mathrm{in}}+E_{\mathrm{out}}.
\end{aligned}
$$

In coefficient form,

$$
E_{\mathrm{in}}
=\frac{(\hat c-c)^\top G(\hat c-c)}{c^\top G c},
\qquad
E_{\mathrm{out}}
=\frac{\lVert(I-P)\hat y\rVert^2}{c^\top G c}.
$$

Define the complex coefficients $z=c_{\cos}-i c_{\sin}$ and
$\hat z=\hat c_{\cos}-i\hat c_{\sin}$, together with
$\kappa=\hat z/z$, $g=|\kappa|$, and $\psi=\arg\kappa$. Then

$$
E_{\mathrm{gain}}=(g-1)^2,
\qquad
E_{\mathrm{phase}}=2g(1-\cos\psi),
$$

and $|\kappa-1|^2=E_{\mathrm{gain}}+E_{\mathrm{phase}}$. The signed remainder is

$$
E_{\mathrm{aniso}}
=E_{\mathrm{in}}-E_{\mathrm{gain}}-E_{\mathrm{phase}}
=\frac{(\hat c-c)^\top G(\hat c-c)}{c^\top G c}
-\frac{|\hat z-z|^2}{|z|^2}.
$$

For integer $b$, the cosine and sine over $H$ samples are orthogonal, so
$G=(H/2)I$ and $E_{\mathrm{aniso}}=0$. For fractional $b$, $G$ has off-diagonal terms
from rectangular-window leakage. The gain/phase split is isotropic in coefficient space,
while $E_{\mathrm{in}}$ is a waveform energy weighted by $G$; their difference is
$E_{\mathrm{aniso}}$. It can be positive or negative and is not an energy. The identity
$E_{\mathrm{total}}=E_{\mathrm{gain}}+E_{\mathrm{phase}}+E_{\mathrm{aniso}}+E_{\mathrm{out}}$
holds exactly for every cell.


### C.1 Empirical checks

We apply the decomposition to high-error cells, using $\mathrm{NMSE}>0.5$ only as a
descriptive cut. Among the 11 natural failures, gain dominates at 7 bands and phase at 4;
out-of-band error never dominates. The components vary across bands, but they are the magnitude and angle of a per-band
complex factor (Appendix C.2). There is no shared correction; one factor per band explains
most in-band error at six bands. These checks are descriptive and are not used to fit a
correction.

### C.2 Per-band complex miscalibration

For each failing natural band, project forecast and target onto the target band, fit one
complex ratio `κ` on the even phases, apply `ẑ/κ` on the odd phases, and measure the
remaining in-band error. The fit uses true band and phase labels; it is a diagnostic, not a
repair. `E_in` is measured on the odd phases; `E_out` is unchanged.

| b | NMSE | E_out | E_in | E_in after κ | reduction | \|κ\| | arg κ | phase spread | class |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 2.07 | 0.35 | 1.72 | 0.05 | 97% | 0.36 | 143° | 4° | calibration |
| 6 | 1.10 | 0.14 | 0.96 | 2.53 | -162% | 0.05 | 61° | 55° | collapse |
| 7 | 0.67 | 0.11 | 0.57 | 0.05 | 90% | 0.34 | 36° | 10° | calibration |
| 9 | 0.51 | 0.13 | 0.38 | 0.08 | 79% | 0.62 | 33° | 7° | calibration |
| 9.75 | 0.60 | 0.08 | 0.50 | 0.06 | 89% | 0.45 | -40° | 8° | calibration |
| 10 | 0.88 | 0.04 | 0.85 | 0.03 | 96% | 0.08 | 6° | 6° | calibration |
| 11 | 0.92 | 0.07 | 0.85 | 0.22 | 75% | 0.12 | -44° | 18° | partial |
| 13 | 0.98 | 0.11 | 0.88 | 0.06 | 93% | 0.45 | -66° | 6° | calibration |
| 13.5 | 1.29 | 0.10 | 1.18 | 0.49 | 58% | 0.29 | 99° | 25° | collapse |
| 14 | 1.00 | 0.20 | 0.81 | 0.59 | 28% | 0.18 | -46° | 26° | collapse |
| 15 | 1.51 | 0.56 | 0.95 | 1.25 | -31% | 0.06 | 62° | 64° | collapse |

Six bands are calibration failures: phase is tracked, but a single complex gain/offset is
wrong; one factor removes 79--97% of held-out in-band error (median 90%). b11 is partial.
Four bands collapse: gains are at most 0.29 and phase spread reaches 25--64°, so a single
factor does not recover them. The factors are not shared across bands.

### C.3 Forecast-only response across models

The κ diagnostic uses only stored forecasts and the known band labels. It can therefore be
repeated for all three models; no internal states are needed. The curves are shown in
Figure C1. Chronos-Bolt acts as a low-pass filter, TimesFM has scattered notches, and
Timestral is mostly flat with isolated notches. The summary below reports the all-band
residual after applying one κ per band, including collapse bands; it is not a claim that a
single factor explains every failure.

![Figure C1](../../experiments/1_residual/figs/kappa.png)

**Figure C1: Forecast-only frequency response.** |κ| and arg κ per band for the three
models. This is a behavioral characterization, not an internal mechanism.

| model | natural NMSE | failing | calib/partial/collapse | in-band after κ | E_out | all-band share |
|---|---:|---:|---:|---:|---:|---:|
| TimesFM 2.5 | 0.284 | 11 | 6/1/4 | 0.102 | 0.045 | 48% |
| Chronos-Bolt | 0.694 | 40 | 4/2/34 | 0.987 | 0.031 | -47% |
| Timestral-209M | 0.055 | 3 | 2/0/1 | 0.022 | 0.012 | 38% |

### C.4 Two-tone superposition

We feed two natural tones at bands b1 and b2, with amplitude ratios 1:1 and 1:0.5 and 16
random phase pairs (480 contexts per model). The single-tone κ curve predicts each
component; we compare that sum with the actual joint in-band coefficients. `e_super` is
the residual of this prediction, `e_joint` the residual of the actual forecast against the
ideal target, and `e_shuffle` uses κ from random unrelated bands. A plug-in inverse filter
is reported as `e_inverse`.

| model | e_super | e_joint | e_shuffle | e_inverse |
|---|---:|---:|---:|---:|
| TimesFM 2.5 | 0.090 | 0.624 | 0.466 | 5.099 |
| Chronos-Bolt | 0.021 | 0.515 | 0.448 | 2.545 |
| Timestral-209M | 0.094 | 0.269 | 0.260 | 0.230 |

Superposition is approximate: κ predicts the composite substantially better than the ideal
target and far better than the shuffle control, but the residual is not zero. A direct
inverse filter is unstable (e_inverse > 1 for TimesFM and Chronos-Bolt), so this is not a
repair. Single-tone calibration does not yet transfer to composite signals; cross-frequency
interference remains.

## Appendix D: Reader and intervention details

### D.1 Readers

Within-band readers use even phases for training and odd phases for testing. The ring
reader fits `c+a cos φ+b sin φ`, projects train/test states into the fitted plane, and
maps those coordinates to the target phasor. PCA2 and PCA4 use train-fold PCA and the same
ridge readout. The pooled reader uses one ridge map trained on all phases of the other
bands and tested on a contiguous block of 10 held-out bands. It receives no band identity;
the known band `b` is used only to synthesize the 32-step waveform. All readers are
diagnostics, not repairs.

The primary comparison is reader NMSE against model `E_in`, because the synthesized probe
has zero out-of-band energy by construction. Within-band readers are upper bounds; the
pooled reader is the shared-code test. A p0 version of the same reader is used only to
check that the input path is not the bottleneck.

### D.2 Intervention

We edit the final-block last token along radial and tangential directions of each band's
fitted ring, at `ε={0.01,0.05,0.1}` times the ring radius. Controls are random in-plane,
random full-state, and plane-normal directions. Baseline and zero-hook forecasts match
the deployed path exactly. The 20-band set includes b15; 19/20 responses are near unit,
and b15 has tangent-phase response -0.690. Associations with ring R² are not positive
(-0.60 radial, -0.40 tangent) but are underpowered at n=20.

## Appendix E: Off-ring filtering

If the p20 format were the only missing piece, removing its off-ring component should
improve the forecast. We fit `c + a cos φ + b sin φ` by least squares on all 16 phases,
replace each state by its fitted value at its own phase, and rerun the deployed head. The
phase labels are already used for the fit, so this adds no information.

Natural mean NMSE drops from 0.284 to 0.279. All 60 bands improve, including all 11 failing
bands; the largest improvement is 0.024. A random removal with the same per-state norm
worsens mean NMSE to 0.329. The median removed component is 0.144 of the ring radius.

The effect is real but small: off-ring distortion sits mostly in directions the head
barely reads, and filtering does not repair the forecast. Ring R² is a symptom of the
band-level miscalibration, not its main cause. This is a diagnostic edit, not a repair.

![Figure E1](../../experiments/2_representation/figs/reprojection.png)

**Figure E1: Off-ring filtering.** Baseline versus filtered NMSE; grey crosses are the
random same-norm control. Points below the dashed line improve.
