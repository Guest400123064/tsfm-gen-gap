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

Zero-shot forecasting has made time series foundation models (TSFMs) increasingly
attractive for applications ranging from energy and transportation to e-commerce and
healthcare. As their results on public benchmarks such as GIFT-Eval and fev-bench continue
to improve, these averages are often treated as evidence of broad generalization. Yet
aggregate performance can conceal systematic failures on narrow but elementary function
classes. Identifying such failures requires evaluation tasks whose targets are known
exactly.

We study one such task: continuing a noiseless sinusoidal wave. Each target patch is an
exact phase rotation of the previous patch, so the sufficient statistics are the band, the
current phase, and the phase advance. This construction removes observation noise and
provides an exact description of the target, while retaining the context-conditioned
rotation that patch-based forecasters must perform. Using TimesFM 2.5 as the primary
case study, with Chronos-Bolt and Timestral as behavioral replications, we find broad but
incomplete generalization.
Failures are interleaved across frequency rather than following a simple cutoff: TimesFM
2.5 has large error at band 7 but accurately continues the same waveform family at band 8
(Figure 1).

We trace this uneven boundary through three levels of analysis. An exact waveform
decomposition separates gain, phase, and out-of-band error; harmonic geometry and
multi-layer probes measure what phase information remains in the predictive state; and
local perturbations test whether the final readout responds to the identified directions.
These analyses reveal a structured, band-specific gap. Failures are heterogeneous at the
waveform level, distorted phase geometry can coexist with decodable target information, and
local causal responses vary across bands. We do not propose a repair or identify a complete
circuit. Our contribution is a diagnostic account of how a strong TSFM partially implements
an elementary rotation family, and of why aggregate benchmarks alone cannot expose this
structure.

![Figure 1](../../experiments/0_failure/figs/teaser.png)

**Figure 1: Natural continuation exposes non-monotone failures.** (a) TimesFM 2.5 NMSE
under natural continuation across 60 bands; the vertical axis is logarithmic. Circles
mark b7 and b8. (b,c) TimesFM forecasts at b7 and b8 with phase zero. Grey curves show
the analytic target; orange curves show the model forecast.

## 2. Problem Formalization

### 2.1 From time steps to patch-relative rotation

Pure-tone continuation is one of the simplest forecasting problems with a nontrivial
frequency parameter. For a sampled tone `x_t = A cos(ωt + φ0)`, a model that identifies the
angular frequency `ω` can extrapolate exactly from two consecutive observations:

```text
x_{t+1} = 2 cos(ω) x_t - x_{t-1}.
```

This is a linear recurrence whose only parameter is `ω`. At the sample level, different
frequencies therefore share the same recurrence form; only the coefficient changes.

Modern TSFMs, however, typically operate on fixed-size patches to shorten the backbone
sequence and extend the effective look-back in time. If the patch embedder is removed, the
backbone sees a sequence of patches rather than a sequence of samples. A patch boundary
generally does not coincide with an integer number of signal periods, so consecutive
patches are related by a phase advance rather than by an identical waveform. For a patch
size `P`, patch `j` and within-patch time `τ` observe

```text
x_j(τ) = A cos(2πbτ/P + φ0 + jΔ),    b = ωP / (2π),
```

where `b` is frequency in cycles per patch and `Δ = 2πb (mod 2π)` is the phase increment
between patches.

This is the sense in which patching changes the problem. In continuous time, knowledge of
`ω` specifies a single local linear recurrence. In patch time, the backbone sees a
sequence of patch tokens (or raw patches if the embedder is removed). In signal space, the
underlying patch vectors lie in a two-dimensional harmonic subspace, and the transition
between consecutive vectors is a rotation by `Δ`. The backbone operates on their
embeddings, not on the raw vectors, so this rotation is a property of the task rather than
an assumed token-space operation. The rotation parameter captures only the boundary phase;
the within-patch frequency `b` is carried by the patch content. The map from `b` to `Δ` is
many-to-one: `b` and `b + 1` have the same `Δ` but different patch content, so a predictor
cannot rely on `Δ` alone. Patching therefore exposes two coordinates: the within-patch band
and the inter-patch advance. Under natural continuation they are coupled by `Δ = 2πb`; they
can be varied separately. The underlying signal is still described by one `ω`; what changes
is the patch-indexed representation available to the backbone. When `b` is an integer,
`Δ = 0` and every patch is identical; continuation degenerates to copying the last patch.

We therefore describe the problem in patch units rather than sample units. We use
`b` cycles per patch as the frequency coordinate, and treat the phase advance `Δ` as a
separate variable. This generalized rotation class contains natural continuation
(`Δ = 2πb`), integer-band copy (`Δ = 0`), non-copy rotations at integer bands, and repeated
or rotated patches at fractional bands. For this class, the band `b`, the phase `φ_T` of
the most recent patch, and the advance `Δ` are predictive sufficient statistics; natural
continuation is the special case `Δ = 2πb`.

### 2.2 Task-aware analytical reference

Let `z_T` be the complex phasor of the most recent patch. Given the sufficient
statistics, the next patch is one explicit rotation, `z_{T+1} = exp(iΔ) z_T`. We use a
task-aware analytical reference: it estimates `b` and `Δ` from the observed context,
projects the final patches at `b_hat`, and applies this rotation. It receives neither `b`
nor `Δ`; both must be inferred from the same context as the model.

The reference is task-aware because it knows the rotation family. It is information-fair,
in that it sees only the context, but its inductive bias is deliberately matched to the
task: it knows the noiseless single-tone structure, whereas a TSFM has a broad learned
prior and may support many tasks. This asymmetry is deliberate. The reference measures what an explicit program with the
correct structural prior can achieve; it is not a neutral test of model capability.

The reference is minimal at the level of sufficient statistics: once these statistics are
known, no further task information is required. It is not claimed to be unique or
computationally minimal. The forecast map also has multiple realizations—recurrence,
direct regression, or lookup can be observationally equivalent on this class—and a shared
model may implement a broader computation that supports other tasks. We do not claim that
a TSFM represents or decodes `b` or `Δ`, and we do not attempt to identify a circuit.

## 3. Behavioral Evaluation

### 3.1 Experiment setup

We evaluate TimesFM 2.5, Chronos-Bolt, and Timestral on 60 bands from 0.25 to 15.0 with
spacing 0.25, 20 phase advances from 0 to $1.9\pi$ with spacing $0.1\pi$, and 16 uniformly
spaced initial phases. The context is 512 samples and the horizon is 32 steps. Each model
sees 19,200 contexts. All models use 512 context samples; Timestral's longer native context
is not used. Inference details, including the median forecast, are in Appendix B.1.

For each $(b,\Delta)$ cell we compute

$$
\mathrm{NMSE}=\frac{\operatorname{mean}\left((\hat y-y)^2\right)}
{\operatorname{mean}\left(y^2\right)}
$$

over the 32 target samples, then average over the 16 initial phases.

### 3.2 Results

Figure 2 shows the TimesFM 2.5 NMSE over the full $b\times\Delta$ grid. NMSE is high over
most of the grid, with a few sharply better regions; failures are not confined to a
narrow set of isolated bands.

![Figure 2](../../experiments/0_failure/figs/heatmap.png)

**Figure 2: Band–advance interaction in TimesFM 2.5.** log10 NMSE over 60 bands and 20
phase advances. White points mark natural continuation, $\Delta=2\pi b$; integer cells
on this path are copy targets. Lower is better.

Table 1 compares the models over four subsets of the corpus.

| corpus | TimesFM 2.5 | Chronos-Bolt | Timestral-209M | Task-aware ref. |
|---|---:|---:|---:|---:|
| All bands, all $\Delta$ | 0.701 | 0.878 | 0.136 | 0.000 |
| Fractional natural | 0.160 | 0.717 | 0.002 | 0.000 |
| Integer controlled | 0.683 | 0.889 | 0.061 | 0.000 |
| Integer natural (copy) | 0.655 | 0.628 | 0.215 | 0.000 |

**Table 1: Mean NMSE by corpus.** Averages are over 16 initial phases and all cells in
each row; lower is better. The task-aware reference is privileged, not a neutral baseline;
its NMSE is at machine precision on this noiseless class, so the column is an exact
reference rather than a fitted model.

Three patterns stand out. First, no model solves the full grid; the full-grid means are
0.70 for TimesFM, 0.88 for Chronos-Bolt, and 0.14 for Timestral. Second, the ordering is
not uniform across subsets: Timestral is strongest overall, while the gap between TimesFM
and Chronos-Bolt depends on the band and advance. On fractional natural cells the means are
0.16, 0.72, and 0.002, so TimesFM and Timestral outperform their copy subsets while
Chronos-Bolt does not. Third, for TimesFM and Timestral the copy subset is not the easiest
one. Integer natural cells, where the target is exactly the last input patch, have mean
NMSE 0.66 for TimesFM, 0.63 for Chronos-Bolt, and 0.21 for Timestral, while the
corresponding integer controlled cells have means 0.68, 0.89, and 0.06.

We additionally decomposed high-error cells into out-of-band, gain, phase, and
anisotropic components; no single correction explains all failing cells. Appendix C gives
the derivation and checks.

## 4. Geometry, Information, and Use

### 4.1 Ring geometry

The behavioral results establish where the forecast fails, not what happens to the
predictive state. A pure tone admits an exact two-dimensional harmonic representation:
varying phase traces a circle in a cosine/sine plane. A trained network need not adopt
this geometry, but its presence provides a concrete hypothesis about how phase could be
represented.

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

### 4.2 Information without use

Ring quality alone is not a sufficient measure of representational capacity. We compare
the landmark plane with PCA2 and PCA4 target-phasor probes, fitting PCA and regression
without held-out phases. At bands 5 and 7, final-block ring fits are 0.386 and 0.221,
whereas PCA4 target `R²` reaches 0.998 and 0.955. Thus, a distorted two-dimensional ring
can coexist with highly recoverable target information in a slightly larger subspace.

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

Geometry and decoding therefore distinguish two quantities: the regularity of the state
manifold and the information available to an external probe. They are related but not
interchangeable; in particular, decodability alone does not establish model use.

### 4.3 Local causal use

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

These results provide causal evidence that the final readout uses the ring-aligned
directions. They do not identify a circuit, exclude band-specific lookup mappings, or
demonstrate that a global rotation operation is implemented. Nor are they a repair: a
local response measured at one band need not transfer to another, and target-band
corrections cannot address out-of-band error by themselves.

Taken together, the three measurements dissociate geometry, information, and use. A
distorted ring can coexist with decodable target information, and the readout can respond
to ring-aligned directions without that response transferring uniformly across bands. The
failure is therefore not an absence of geometry or information; it is a band-specific
mapping from retained information to forecast.

## 5. Related Work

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

## 6. Discussion and Conclusion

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
because the data-generating process is known.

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

## Appendix A: Patch-relative frequency and phase advance

Let `f` be frequency in cycles per sample and let `P = 32` be the patch size. The
patch-relative band is `b = P f`. For a continuous tone with phase `φ0`,

```text
x(t) = A cos(2π f t + φ0)
     = A cos(2π b t / P + φ0).
```

At patch boundaries `t = jP`, the phase is `φ0 + 2π j b`. The phase increment between
adjacent patches is therefore

```text
Δ = 2π b  (mod 2π).
```

If `b` is an integer, `Δ = 0`: the patch at every boundary has the same phase, and natural
continuation is exactly the copy task. If `b` is fractional, `Δ ≠ 0`: the within-patch
frequency is unchanged, but consecutive patches are related by a phase rotation.

Patching therefore does more than rescale frequency. It makes the per-patch phase advance
an independent degree of freedom. Our controlled sweep varies `Δ` while holding `b` fixed:
at integer `b`, non-zero advances break the copy solution; at fractional `b`, they separate
the signal frequency from the requested rotation. This is why the main text uses
`b` cycles per patch rather than `f` cycles per sample.

A length-32 patch at fractional `b` is not periodic, so cosine/sine projections at
neighboring frequencies are not orthogonal. We therefore use a least-squares projection
onto the cosine/sine basis at a candidate `b`; the fit is exact when the candidate equals
the signal band. At integer `b` this reduces to the orthogonal harmonic projection. The phase-ratio reference follows directly from
`z_{j+1} = exp(iΔ) z_j`.

## Appendix B: Inference details and cross-model heatmaps

### B.1 Inference protocol

All models receive the same 512-sample noiseless context and return a 32-step forecast.
We use the median forecast: TimesFM 2.5 uses its point forecast, Chronos-Bolt uses the
0.5 quantile, and Timestral uses its median output. No covariates, output clipping,
rounding, or differencing is applied. Chronos-Bolt receives the full 512-sample context
despite its longer native context; Timestral likewise uses 512 samples rather than its
longer native context. The batch size is 64, and all other model defaults are unchanged. The task-aware
reference searches the 60 candidate bands and estimates $\Delta$ from patch phasors; the
true band and advance are never supplied.

### B.2 Cross-model heatmaps

![Figure B1](../../experiments/0_failure/figs/appendix_heatmaps.png)

**Figure B1: Cross-model band–advance heatmaps.** log10 NMSE for Chronos-Bolt and
Timestral-209M on the same 60-band, 20-advance grid as Figure 2. White points mark
natural continuation.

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
descriptive cut. The four components vary across bands; we observe no shared
gain/phase/out-of-band signature and no single output-space correction that explains all
high-error cells. These checks are descriptive and are not used to fit a correction.
