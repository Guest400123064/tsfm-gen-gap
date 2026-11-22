# Time Series Foundation Models Struggle to Copy a Sine Wave

## Abstract

Time series foundation models (TSFMs) achieve strong aggregate benchmark scores, yet these
averages obscure how models fail on simple cases. We probe TSFMs on the minimal periodic
task: continuing a noiseless sinusoid. Surprisingly, failures concentrate where the task is
easiest. When a tone completes an integer number of cycles per patch, forecasting reduces to
copying the last patch; yet TimesFM 2.5 fails on 9 of 15 such copy bands and Timestral fails
exclusively on them, whereas Chronos-Bolt degrades across most of the tested spectrum,
worsening at higher frequencies. Spectral error decomposition shows that residuals stay
concentrated at the target frequency and follow distinct per-frequency gain-phase profiles.
At 6 of TimesFM's 11 failing bands, a single complex gain removes 79--97% of held-out
in-band error. Probing TimesFM's internals further reveals that target phase remains linearly
decodable from final hidden states at 10 of 11 failing bands and the forecast head responds
selectively to that phase geometry. Band-resolved diagnostics thus expose failure structures
that aggregate metrics conceal.

## 1. Introduction

Time series foundation models (TSFMs) show steady gains on zero-shot benchmarks such as
GIFT-Eval and fev-bench (Das et al., 2024; Ansari et al., 2024; Petralia et al., 2026;
Aksu et al., 2024; Shchur et al., 2026), yet aggregate scores can mask regime-specific
errors, spectral blind spots, and failures on simple periodic signals (Wang et al., 2026;
Wang et al., 2025; Datta Gupta, 2025). To probe beneath those averages, we test TSFMs on
continuing a noiseless sinusoid. Measuring frequency in cycles per 32-sample patch, integer
frequencies repeat each patch, reducing continuation to copying, whereas fractional
frequencies advance the phase from patch to patch.

Copying should be the easier regime. Yet, for TimesFM 2.5 and Timestral, it proves
disproportionately harder than phase rotation: TimesFM 2.5 fails mostly on copy bands
(including $b=7$ while succeeding near $b=8$; Figure 1), Timestral fails only on copy bands,
and Chronos-Bolt degrades broadly across frequencies, worsening toward the high end.

Decomposing errors in frequency space shows that non-trivial errors lie primarily in-band
rather than drifting off-frequency. Fitting a single complex gain per band across initial
phases captures much of this in-band distortion, e.g., scaling and phase-shifting TimesFM's
output at $b=7$, and reveals distinct spectral signatures across models: scattered notches
for TimesFM, broad high-frequency attenuation for Chronos-Bolt, and integer-band dips for
Timestral.

Looking inside TimesFM, we ask whether failure reflects lost information or a faulty
readout. For each held-out block of ten bands, one linear readout with shared weights is
fitted on the other 50 bands. It receives only the final hidden state, with no band or phase
input; the known band is used only to synthesize and score the predicted phasor. This
readout beats both the model's in-band error and a shuffled-target control at 10 of 11
failing bands. The final states retain a strong first-harmonic phase component, and local
radial and tangential edits steer output log-amplitude and phase at near-unit rates. Together
with the forecast-only profiles, these diagnostics expose rich failure structure that
aggregate scores leave hidden.

![Figure 1](../../experiments/0_failure/figs/teaser.png)

**Figure 1: A frequency sweep exposes band-specific failure.** (a) Zero-shot NMSE of
TimesFM 2.5 across 60 bands; circles mark $b=7$ and $b=8$. A model that generalized across
this function class should produce a flat, near-zero profile, but the sweep contains many
sharp notches. (b, c) Forecasts at these two copy bands, where the target is exactly the
last input patch: $b=7$ fails catastrophically, while $b=8$ is almost exact. A preference
for lower frequencies cannot explain this reversal, since $b=8$ is the higher frequency.

## 2. Task and Measurements

### 2.1 Pure-tone continuation

Each input is a noiseless tone

$$
x(t)=\sqrt{2}\,\cos\!\left(\frac{2\pi b\,t}{32}+\phi_0\right),\qquad t=0,\dots,543,
$$

where $b$ is the band in cycles per 32-sample patch and $\phi_0$ is the initial phase. The
context is $x(0{:}512)$, sixteen patches, and the target is the next patch,
$y(\tau)=x(512+\tau)$ for $\tau=0,\dots,31$. From one patch to the next the phase advances
by $\Delta=2\pi b \pmod{2\pi}$.

At integer $b$, $\Delta=0$ and the target equals the last input patch,
$y(\tau)=x(480+\tau)$; we call these copy bands. At fractional $b$, the target is the last
patch rotated in phase by $\Delta$; we call these rotation bands. We use 60 bands,
$b\in\{0.25,0.5,\dots,15\}$, and 16 initial phases $\phi_0=2\pi k/16$, giving 960 contexts
per model. TimesFM 2.5 and Timestral use 32-sample patches. Chronos-Bolt uses 16-sample
patches, so its own patches repeat exactly only at even $b$; the 32-sample window repeats
at every integer $b$. A task-aware analytical reference solves every context to machine
precision (Appendix A).

### 2.2 Error measurements

For one forecast $\hat y$ with target $y$,

$$
\mathrm{NMSE}=\frac{\lVert \hat y-y\rVert^2}{\lVert y\rVert^2},
$$

and band-level NMSE averages over the 16 initial phases.

**In-band and out-of-band error.** Let $\Phi_b\in\mathbb{R}^{32\times 2}$ have columns
$\cos(2\pi b\tau/32)$ and $\sin(2\pi b\tau/32)$, and let
$P_b=\Phi_b\Phi_b^{\dagger}$ be the projection onto the target band. Because $P_b y=y$,
the error splits exactly into

$$
\mathrm{NMSE}=E_{\mathrm{in}}+E_{\mathrm{out}},\qquad
E_{\mathrm{in}}=\frac{\lVert P_b\hat y-y\rVert^2}{\lVert y\rVert^2},\qquad
E_{\mathrm{out}}=\frac{\lVert (I-P_b)\hat y\rVert^2}{\lVert y\rVert^2}.
$$

A 32-sample window resolves frequency to roughly $\pm 0.5$ band, so "in-band" means near
the target frequency at this resolution (Appendix C).

**Complex gain.** Write the band coefficients $c=\Phi_b^{\dagger}y$ and
$\hat c=\Phi_b^{\dagger}\hat y$ as phasors $z=c_{\cos}-i\,c_{\sin}$ and
$\hat z=\hat c_{\cos}-i\,\hat c_{\sin}$. For each band we fit one complex gain on the eight
even initial phases,

$$
\hat\kappa_b=\frac{\sum_{k\ \mathrm{even}}\hat z_k\,\bar z_k}
{\sum_{k\ \mathrm{even}}|z_k|^2},
$$

and evaluate it on the eight odd phases. The magnitude $|\hat\kappa_b|$ is the band's
amplitude gain and $\arg\hat\kappa_b$ its phase offset. If the in-band output at band $b$
equals $\hat\kappa_b z$ for every initial phase, one complex number describes its entire
in-band behavior there. We measure how well this holds by the held-out reduction in
in-band error: divide odd-phase forecasts by $\hat\kappa_b$ and compare with the
unmodified odd-phase $E_{\mathrm{in}}$. The full per-band table is in Appendix D.

## 3. Where Models Fail

Table 1 compares copy and rotation bands. We call a band failing when its NMSE exceeds
0.5; the cut is descriptive, and the medians tell the same story.

| | TimesFM 2.5 | Chronos-Bolt | Timestral |
|---|:---:|:---:|:---:|
| Failing copy bands (of 15) | **9** | 9 | **3** |
| Failing rotation bands (of 45) | 2 | 31 | 0 |
| Median NMSE, copy bands | 0.674 | 0.889 | 0.117 |
| Median NMSE, rotation bands | 0.072 | 0.954 | 0.0014 |
| Copy band worse than both neighbors | 11/15 | 7/15 | 14/15 |

**Table 1: Copy and rotation bands.** Natural continuation, 16 initial phases per band.
"Neighbors" are the rotation bands at $b\pm 0.25$.

For TimesFM 2.5 and Timestral, copying is the harder case. TimesFM fails on most copy
bands and on almost no rotation bands, and its median copy-band error is nearly ten times
its median rotation-band error. All three of Timestral's failures are copy bands, and 14
of its 15 copy bands are worse than both rotation neighbors. Chronos-Bolt fails on most
bands of both kinds, with errors that grow with frequency. The task-aware reference solves
every context exactly, so each failure occurs on an input whose continuation is fully
determined by the context.

A controlled grid that varies $\Delta$ independently of $b$ appears in Appendix E as an
out-of-distribution diagnostic.

## 4. How Models Fail

### 4.1 Errors stay at the target frequency

Table 2 splits each band's error into its in-band and out-of-band parts.

| | TimesFM 2.5 | Chronos-Bolt | Timestral |
|---|:---:|:---:|:---:|
| Bands with NMSE $\ge 0.05$ | 36 | 54 | 8 |
| Bands with $E_{\mathrm{in}}>E_{\mathrm{out}}$ | **36/36** | **54/54** | **8/8** |
| In-band share of total error | 0.84 | 0.96 | 0.79 |
| Lowest per-band in-band share | 0.63 | 0.65 | 0.61 |

**Table 2: In-band error dominates.** Shares are pooled over the bands with
$\mathrm{NMSE}\ge 0.05$.

On every band with non-trivial error, for all three models, most of the error lies at the
target frequency. Out-of-band error dominates only on bands that are already close to
correct ($\mathrm{NMSE}\le 0.03$), where small leakage is a large fraction of a small
error. The models place their forecasts at roughly the right frequency and get the
amplitude and phase wrong.

### 4.2 One complex gain per frequency

Within the band, a single complex gain per frequency describes the coherent failures. At
$b=7$, TimesFM has $|\hat\kappa_7|=0.34$ and $\arg\hat\kappa_7=36^\circ$, and the
per-phase offsets stay within $10^\circ$ of that value: whatever the initial phase, the
model returns the copied waveform at a third of its amplitude and shifted by $36^\circ$.
Six of TimesFM's eleven failing bands have phase spread at most $10^\circ$; dividing their
held-out forecasts by $\hat\kappa_b$ removes 79--97% of in-band error. At four failing
bands ($b=6, 13.5, 14, 15$) the gain falls to 0.29 or below and the phase offset varies by
$25^\circ$--$64^\circ$ across inputs, so the model returns little coherent signal there.
Appendix D lists every failing band and its gain-phase fit.

### 4.3 Gain and phase profiles

Plotting $\hat\kappa_b$ across bands gives each model a gain-phase profile (Figure 2).

![Figure 2](../../experiments/1_residual/figs/kappa.png)

**Figure 2: Gain-phase profiles.** $|\hat\kappa_b|$ (top) and $\arg\hat\kappa_b$ (bottom)
for the three models over 60 bands. Phase is weakly identified where the gain is near zero.

The three profiles differ in shape:

- **TimesFM 2.5** keeps $|\hat\kappa_b|\ge 0.75$ below $b=5$ and has scattered notches
  above. The deepest notches sit at copy bands: $|\hat\kappa_b|\le 0.12$ at
  $b=6, 10, 11, 15$. Phase offsets reach $143^\circ$ at $b=5$.
- **Chronos-Bolt** behaves as a low-pass filter. Its gain stays at or above 0.89 up to
  $b=2$, becomes irregular between $b=2$ and $b=9$, and is at most 0.031 at every band from
  $b=9.5$ upward except $b=12$.
- **Timestral** has a flat profile with six dips, and all six fall on copy bands
  ($b=7, 10, 11, 13, 14, 15$). The deepest is $b=15$, with gain 0.16.

The copy failures from Section 3 thus appear in the profiles as notches at integer bands
for TimesFM and Timestral, while Chronos-Bolt's failures appear as a frequency cutoff.

## 5. Inside TimesFM

Does a failed forecast mean that TimesFM has lost the phase information needed for the
target? We examine the last-token state $p_{20}$ after transformer block 20 and fit
$h(\phi)=c+a\cos\phi+b'\sin\phi$ on the eight even phases, testing on the eight odd phases.
At $b=8$, the states trace an almost exact ring (held-out $R^2=0.999$). At the badly
failing $b=7$, the trajectory is strongly distorted but retains a substantial
first-harmonic component ($R^2=0.609$; Figure 3). Across all 60 bands, ring $R^2$ and NMSE
have Spearman correlation $\rho=-0.820$: failing bands tend to have more distorted rings.

![Figure 3](../../experiments/2_representation/figs/ring_examples.png)

**Figure 3: TimesFM 2.5 phase states at two copy bands.** Each panel uses a separate
two-component PCA of the 16 $p_{20}$ states. Panels share axis limits, but PC directions
are not aligned across bands. Filled points are even phases used to fit the dashed harmonic
ring; open points are held-out odd phases.

Readout provides a stronger test of persistent information. For each held-out block of ten
bands, we fit a ridge reader with shared weights on the other 50 bands. It receives $p_{20}$,
with no band or phase input, and predicts the target phasor; $b$ is used only to synthesize
and score the waveform. We train a shuffled-target control to test probe selectivity (Hewitt
and Liang, 2019). The reader beats both the model's in-band error and this control at 10 of
11 failing bands; at $b=13.5$, it beats the model but not the control. A shared linear
readout therefore transfers to most failing bands: target phase information remains linearly
accessible in their states, although this readout does not identify the computation used by
the deployed forecast head (Huang and Chang, 2025; Appendix F.2).

The forecast head also remains causally responsive to the ring geometry. We perturb $p_{20}$
along radial and tangential directions by $\epsilon\in\{0.01,0.05,0.1\}$ times the ring
radius. At $b=7$, radial edits change output log-amplitude and tangent edits change phase,
with near-unit diagonal and small cross responses at all three scales (Table 3). Across 20
tested bands at $\epsilon=0.05$, median absolute diagonal responses are 1.005 and 1.003; 19
bands are near unit, with $b=15$ the exception.

| | Radial gain | Radial phase | Tangent gain | Tangent phase |
|---:|---:|---:|---:|---:|
| $\epsilon=0.01$ | 1.006 | -0.017 | 0.012 | 1.009 |
| $\epsilon=0.05$ | 1.007 | -0.017 | 0.012 | 1.008 |
| $\epsilon=0.10$ | 1.009 | -0.017 | 0.012 | 1.006 |

**Table 3: Local response matrix at $b=7$.** Central differences of output log-amplitude
and phase, normalized by $\epsilon$; phase is in radians. Near-constant diagonal responses
across $\epsilon$ indicate local linearity.

If the in-band forecast is approximately $\hat\kappa_b$ times the target, locally linear
radial and tangent responses are expected to be near unit. Table 3 therefore serves mainly
as a consistency check on Section 4.2. The direction controls are more informative. At $b=7$
and $\epsilon=0.05$, radial edits change output log-amplitude by about 0.05 and tangent edits
change phase by about 0.05; plane-normal and random full-state edits of the same size produce
mean absolute changes of only 0.002--0.003 in either coordinate (Appendix F.4). The head's
response is thus selective for the ring plane.

Taken together, TimesFM retains linearly decodable target phase in most failing bands, and
its head selectively reads the ring plane. These results connect phase retention and
selective head readout with the band-specific forecast mismatch summarized by $\hat\kappa_b$,
without localizing its cause to a single component.

## 6. Related Work

Evaluation studies have shown that TSFMs can fail on synthetic periodic and compositional
tasks and that aggregate zero-shot scores can hide specific blind spots (Datta Gupta, 2025;
Karaouli et al., 2025; Potosnak et al., 2025; Wang et al., 2025; Wang et al., 2026).
Failure catalogs and benchmarks such as GIFT-Eval and fev-bench record where models fail
across many settings (Aksu et al., 2024; Shchur et al., 2026); we complement them by
characterizing the form of the error on one task with an exact answer. Work on patching and
frequency-dependent design biases motivates measuring frequency in cycles per patch (Yu et
al., 2025; Das et al., 2024; Chronos-Bolt model card). Interpretability work on TSFMs studies
internal representations and interventions (Wiliński et al., 2025; Pandey et al., 2025;
Chemeris et al., 2026; Yang et al., 2026); we use a focused TimesFM case study to connect
phase geometry and causal responses with forecast-level profiles. The distinction between
decodability and causal use is central to probing (Belinkov, 2022; Huang and Chang, 2025).

Concurrent work, *Foundations without Fundamentals*, likewise examines basic zero-shot
failures via a suite of unit tests and shows that fine-tuning can improve simple forecasting
at the cost of degraded performance on other fundamental patterns (Ghoroghchian et al.,
2026). Rather than proposing a test suite or fine-tuning trade-off, our contribution is a
fine-grained structural analysis of the errors themselves---showing how residuals decompose
by frequency band and how internal phase structure relates to output distortion.

## 7. Conclusion

Leading TSFMs can fail on a sine-wave continuation whose answer is already present in the
context. These failures have band-resolved structure: gain-phase profiles separate
model-specific error patterns, while the TimesFM case study finds distorted but persistent
phase geometry and local head responses.

Why these failures arise remains open. Patch alignment is one candidate mechanism.
Architecture, training objectives, the frequency content of pretraining data, and
interactions among them could all produce band-specific behavior. Controlled retraining and
architectural ablations are needed to distinguish these causes.

The immediate implication is for evaluation. Aggregate real-world benchmarks measure
average forecast quality, but controlled generative tasks expose failure modes that
averages hide and provide a precise target for studying their causes. Per-frequency
residual profiles offer a cheap diagnostic for studying those causes and evaluating
candidate repairs.

## Limitations

We study one noiseless function class at fixed amplitude, with a 512-sample context and a
32-sample horizon. This deliberate control limits ecological validity: the task isolates a
specific failure mode, and average real-world performance lies outside its scope. The
in-band split resolves frequency only to about $\pm 0.5$ band. The complex gain
$\hat\kappa_b$ is a description fitted with true targets on half the phases; it summarizes
forecast behavior, while Section 5 examines internal responses separately. We have no
theory that predicts $\hat\kappa_b$, and the failing threshold of 0.5 is descriptive.

Model coverage is also limited. We evaluate only three patch-based TSFMs, and the internal
analysis covers a single TimesFM 2.5 checkpoint. The relative contributions of architecture,
training loss, and data remain unresolved, and the same taxonomy need not hold for other
model families.

## Appendix A. Task Details and Analytical Reference

### A.1 Patch-relative frequency

Let $f$ be frequency in cycles per sample and $P=32$ the patch length, so $b=Pf$. At patch
boundaries $t=jP$ the phase is $\phi_0+2\pi jb$, and the per-patch advance is
$\Delta=2\pi b \pmod{2\pi}$. Integer $b$ gives $\Delta=0$, so natural continuation is
copying; fractional $b$ gives a rotation. Appendix E varies $\Delta$ at fixed $b$.

A 32-sample patch at fractional $b$ holds a non-integer number of cycles, so cosine and
sine at neighboring bands are correlated over the window. We therefore use the
least-squares projection $\Phi_b^{\dagger}$, which recovers the exact coefficients when the
candidate band equals the signal band and reduces to the orthogonal harmonic projection at
integer $b$.

### A.2 Task-aware analytical reference

The reference estimates the band from the context, projects the final patches at that
band, estimates the per-patch advance from their phasors, and applies the rotation

$$
z_{T+1}=e^{i\hat{\Delta}} z_T.
$$

It receives neither $b$ nor $\Delta$ and searches the 60 candidate bands. It knows the
noiseless single-tone family, so it measures what an explicit program with the matching
structural prior achieves; its error is at machine precision on every context.

## Appendix B. Inference Protocol

All models receive the same 512-sample noiseless context and return a 32-step median
forecast: TimesFM 2.5 uses its point forecast, Chronos-Bolt its 0.5 quantile, and
Timestral its median output. We apply no covariates, clipping, rounding, or differencing.
Chronos-Bolt and Timestral use 512 samples, shorter than their native maximum contexts.
Batch size is 64, and all other settings are library defaults.

## Appendix C. Exact Error Decomposition

Let $H=32$ be the target length. For band $b$, collect the harmonic basis

$$
\phi_b(\tau)=
\begin{bmatrix}
\cos(2\pi b\tau/32)\\
\sin(2\pi b\tau/32)
\end{bmatrix},
\qquad \tau=0,\dots,H-1,
$$

in $\Phi\in\mathbb{R}^{H\times 2}$. The target satisfies $y=\Phi c$. With

$$
G=\Phi^\top\Phi,
\qquad
P=\Phi G^{-1}\Phi^\top,
$$

write $\hat c=\Phi^\dagger\hat y$ and $\hat y=P\hat y+(I-P)\hat y$. Since $Py=y$ and
$(I-P)\hat y\perp P\hat y$,

$$
\begin{aligned}
E_{\mathrm{total}}
&=\frac{\lVert\hat y-y\rVert^2}{\lVert y\rVert^2}
=\frac{\lVert P\hat y-y\rVert^2}{\lVert y\rVert^2}
+\frac{\lVert(I-P)\hat y\rVert^2}{\lVert y\rVert^2}\\
&=E_{\mathrm{in}}+E_{\mathrm{out}},
\end{aligned}
$$

with

$$
E_{\mathrm{in}}
=\frac{(\hat c-c)^\top G(\hat c-c)}{c^\top G c},
\qquad
E_{\mathrm{out}}
=\frac{\lVert(I-P)\hat y\rVert^2}{c^\top G c}.
$$

With phasors $z=c_{\cos}-ic_{\sin}$, $\hat z=\hat c_{\cos}-i\hat c_{\sin}$, and the
per-forecast ratio $\kappa=\hat z/z$ with $g=|\kappa|$ and $\psi=\arg\kappa$,

$$
E_{\mathrm{gain}}=(g-1)^2,
\qquad
E_{\mathrm{phase}}=2g(1-\cos\psi),
\qquad
|\kappa-1|^2=E_{\mathrm{gain}}+E_{\mathrm{phase}}.
$$

The signed remainder

$$
E_{\mathrm{aniso}}
=E_{\mathrm{in}}-E_{\mathrm{gain}}-E_{\mathrm{phase}}
=\frac{(\hat c-c)^\top G(\hat c-c)}{c^\top G c}
-\frac{|\hat z-z|^2}{|z|^2}
$$

vanishes at integer $b$, where $G=(H/2)I$. At fractional $b$, $G$ has off-diagonal terms
from window leakage, and $E_{\mathrm{aniso}}$ can take either sign. The identity
$E_{\mathrm{total}}=E_{\mathrm{gain}}+E_{\mathrm{phase}}+E_{\mathrm{aniso}}+E_{\mathrm{out}}$
holds exactly for every forecast.

### C.1 Empirical checks

Among TimesFM's eleven failing bands, gain error dominates at seven and phase error at
four; out-of-band error dominates at none. Gain and phase are the magnitude and angle of
the same per-band factor $\hat\kappa_b$ (Appendix D).

## Appendix D. Complex Gain Fitting and Per-Band Tables

### D.1 Fitting

For each model and band, $\hat\kappa_b$ is the complex least-squares ratio of forecast to
target phasors over the eight even phases (Section 2.2). Because every target has the same
amplitude, $\hat\kappa_b$ equals the mean of the per-phase ratios $\hat z_k/z_k$ over those
phases. Phase spread is the standard deviation of $\arg(\hat z_k/z_k)$ around
$\arg\hat\kappa_b$. The reduction column divides odd-phase forecast phasors by
$\hat\kappa_b$ and reports the fraction of odd-phase $E_{\mathrm{in}}$ removed. Among failing
bands, calibration requires corrected held-out $E_{\mathrm{in}}<0.3$ and phase spread below
$15^\circ$; partial requires only $E_{\mathrm{in}}<0.3$; all others are collapse.

### D.2 TimesFM failing bands

| $b$ | NMSE | $E_{\mathrm{out}}$ | $E_{\mathrm{in}}$ | $E_{\mathrm{in}}$ after $\hat\kappa_b$ | reduction | $|\hat\kappa_b|$ | $\arg\hat\kappa_b$ | spread | label |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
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

At collapse bands the gain is small, so dividing by it amplifies the remaining
phase-dependent error; negative reductions reflect that amplification.

### D.3 Labels across models

| model | failing bands | calibration | partial | collapse |
| :--- | :---: | :---: | :---: | :---: |
| TimesFM 2.5 | 11 | 6 | 1 | 4 |
| Chronos-Bolt | 40 | 4 | 2 | 34 |
| Timestral | 3 | 2 | 0 | 1 |

Most of Chronos-Bolt's failures are collapse bands above $b\approx 9.5$, where its gain is
near zero.

## Appendix E. Controlled Phase-Advance Grid

To separate band from advance, we also evaluate tones whose per-patch advance is set
independently of the band,

$$
x_j(\tau)=\sqrt{2}\,\cos\!\left(\frac{2\pi b\tau}{32}+\phi_0+j\Delta\right),
\qquad j=0,\dots,15, \; \tau=0,\dots,31,
$$

with 20 advances $\Delta\in\{0,0.1\pi,\dots,1.9\pi\}$ at each of the 60 bands. Natural
continuation is the case $\Delta=2\pi b \pmod{2\pi}$. Other advances introduce phase jumps
at patch boundaries, so these cells are an out-of-distribution diagnostic.

| corpus | TimesFM 2.5 | Chronos-Bolt | Timestral | reference |
| :--- | :---: | :---: | :---: | :---: |
| Full grid (natural and controlled) | 0.701 | 0.878 | 0.136 | 0.000 |
| Integer bands, controlled advances | 0.683 | 0.889 | 0.061 | 0.000 |

![Figure E1](../../experiments/0_failure/figs/appendix_heatmaps.png)

**Figure E1: Controlled band-advance grids for all three models.** $\log_{10}$ NMSE over 60
bands and 20 advances. White points mark natural continuation.

## Appendix F. Additional TimesFM Analyses

This appendix adds per-layer geometry, within-band readers, and intervention details to
Section 5. We write $p_0$ for the tokenizer output and $p_N$ for transformer block $N$, using
last-token states on the 960 natural contexts.

### F.1 Phase-ring geometry

A pure tone traces a circle as its phase varies. At each band we fit

$$
h(\phi)=c+a\cos\phi+b'\sin\phi
$$

on the eight even phases and evaluate on the eight odd phases. The summary figure reports
these fits across layers. At $p_0$, held-out $R^2$ is 0.994--0.9996 at every band. At
$p_{20}$ it ranges from 0.384 to 0.999; rings stay near-exact at working bands and distort at
failing bands.

### F.2 Phase readers

Readers predict the target phasor $\hat z$ from a state, and we synthesize

$$
\hat y(\tau)=\Re\!\left(\hat z\,e^{i2\pi b\tau/32}\right),
$$

comparing reader NMSE with model $E_{\mathrm{in}}$ because the synthesized forecast has no
out-of-band energy. Within-band readers (ring, PCA2, PCA4) train on even phases and test on
odd phases separately at each band. The best of the three beats model $E_{\mathrm{in}}$ at
all 60 bands and serves as an upper bound. For the shared reader in Section 5, the
shuffle-control exception at $b=13.5$ has reader NMSE 1.008 versus 0.489 for the control. At
the 24 working bands, the model is more precise than the shared reader.

![Figure F1](../../experiments/2_representation/figs/figure3.png)

**Figure F1: Geometry and readers.** (a) Held-out ring $R^2$ by band and layer. (b) $p_{20}$
ring $R^2$ against model NMSE; orange marks copy bands, blue rotation bands. (c) Reader
NMSE against model $E_{\mathrm{in}}$; the dashed line is $y=x$.

### F.3 Off-ring filtering

We fit the ring on all 16 phases, replace each $p_{20}$ state by its fitted value at its
own phase, and rerun the forecast head. Mean NMSE moves from 0.284 to 0.279, and the largest
improvement at a failing band is 0.024. Moving each state by a random direction of the same
norm raises mean NMSE to 0.329. The head responds to edits of this size, and the off-ring
component lies mostly in directions it barely reads.

![Figure F2](../../experiments/2_representation/figs/reprojection.png)

**Figure F2: Off-ring filtering.** Baseline against filtered NMSE; grey crosses are the
random same-norm control.

### F.4 Ring-direction interventions

The table reports the full local response matrices for the 20 tested bands at
$\epsilon=0.05$, using the directions and central differences defined for Table 3.

| $b$ | Radial gain | Radial phase | Tangent gain | Tangent phase |
|---:|---:|---:|---:|---:|
| 0.25 | 1.005 | 0.000 | 0.001 | 1.011 |
| 1 | 0.984 | -0.007 | 0.003 | 1.003 |
| 1.75 | 0.994 | 0.001 | -0.001 | 0.999 |
| 2.5 | 0.995 | -0.001 | 0.000 | 1.002 |
| 3.25 | 0.996 | 0.003 | -0.002 | 0.996 |
| 4 | 0.999 | 0.002 | -0.001 | 1.000 |
| 4.75 | 1.003 | 0.002 | -0.002 | 0.998 |
| 5.5 | 1.005 | 0.005 | -0.002 | 1.002 |
| 6.25 | 0.999 | 0.010 | -0.010 | 0.999 |
| 7 | 1.007 | -0.017 | 0.012 | 1.008 |
| 7.75 | 1.001 | -0.001 | 0.004 | 1.010 |
| 8.5 | 1.028 | 0.020 | -0.010 | 1.022 |
| 9.25 | 1.000 | 0.003 | -0.003 | 0.998 |
| 10 | 1.031 | 0.007 | 0.012 | 1.063 |
| 10.75 | 1.006 | 0.002 | 0.002 | 1.006 |
| 11.5 | 1.091 | 0.027 | -0.083 | 1.077 |
| 12.25 | 1.026 | -0.010 | 0.011 | 1.019 |
| 13 | 1.031 | 0.043 | -0.036 | 1.026 |
| 13.75 | 1.004 | 0.006 | -0.001 | 0.999 |
| 15 | 1.084 | -0.089 | -0.095 | -0.690 |

**Table F1: Per-band local response matrices at $\epsilon=0.05$.** Gain and phase entries
are central differences normalized by $\epsilon$; phase is in radians.
