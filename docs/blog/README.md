# Time Series Foundation Models Struggle on Circle Maps

## Abstract

Time series foundation models achieve strong aggregate performance across diverse
real-world benchmarks, but aggregate evaluation can conceal structured failures on
elementary function classes. We study pure-tone continuation, a noiseless forecasting
task in which each target patch is an exact phase rotation of the previous patch. Using
TimesFM 2.5 as the main case study and Chronos-Bolt and Timestral as behavioral
replications, we find that TimesFM exhibits broad but incomplete generalization:
successful and failing frequencies are interleaved, and neither frequency nor integer
status alone determines the outcome. Internal analysis of TimesFM 2.5 shows that the input representation is not
the bottleneck: tokenizer phase rings are near-exact at every natural band. Average ring quality
declines with depth, and p20 ring quality is strongly associated with forecast error. The
target phasor nevertheless remains linearly recoverable within each band. A coarse reader
pooled across held-out bands beats the model's in-band error at every failing band, but
not at working bands where the model is more precise. Local ring-direction interventions
are near unit on most tested bands, with b15 as an exception. Removing the p20 off-ring
component improves every failing band, but only modestly. This is consistent with a
band-local representation gap upstream of an intact local head, not a missing code or a
disconnected readout. We do not identify a
repair or a circuit; controlled generative tasks expose structure that aggregate scores
conceal.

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
case study, with Chronos-Bolt and Timestral as behavioral replications, we find that
TimesFM exhibits broad but incomplete generalization. Failures are interleaved across
frequency rather than following a simple cutoff: TimesFM 2.5 has large error at band 7 but
accurately continues the same waveform family at band 8 (Figure 1).

We trace this uneven boundary through three measurements on TimesFM 2.5. First, harmonic
geometry at `p0` and `p20` asks whether the input and the backbone retain a phase ring.
Second, a phasor reader converts a p20 state into a 32-step forecast, so decodability is
scored in the same NMSE units as the model and can be compared with its in-band error;
a second reader is pooled across bands to test whether the code is shared. Third, local
ring-direction perturbations ask whether the final head responds to the measured geometry.
We do not propose a repair, identify a circuit, or generalize the internal results beyond
this checkpoint. The contribution is a diagnostic account of how a strong TSFM partially
represents an elementary rotation family, and of why aggregate benchmarks alone cannot
expose this structure.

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

Natural continuation is the primary behavior slice. We also evaluate a controlled
$\Delta$ grid as an out-of-distribution stress test: a per-patch phase jump that does not
correspond to a continuous tone can create a discontinuity at the patch boundary, so these
cells are a diagnostic, not a second natural benchmark. For each $(b,\Delta)$ cell we compute

$$
\mathrm{NMSE}=\frac{\operatorname{mean}\left((\hat y-y)^2\right)}
{\operatorname{mean}\left(y^2\right)}
$$

over the 32 target samples, then average over the 16 initial phases.

### 3.2 Results

Figure 2 shows the TimesFM 2.5 NMSE over the full $b\times\Delta$ grid. NMSE is high over
much of the grid (49% of cells exceed 0.5), with a few sharply better regions; failures
are not confined to a narrow set of isolated bands.

![Figure 2](../../experiments/0_failure/figs/heatmap.png)

**Figure 2: Controlled band–advance stress test in TimesFM 2.5.** log10 NMSE over 60
bands and 20 phase advances. White points mark natural continuation, $\Delta=2\pi b$;
integer cells on this path are copy targets. The nonnatural grid is an out-of-distribution
diagnostic, not the primary natural benchmark. Lower is better.

Table 1 compares the models over four subsets of the corpus.

| corpus | TimesFM 2.5 | Chronos-Bolt | Timestral-209M | Task-aware ref. |
|---|---:|---:|---:|---:|
| Fractional natural | 0.160 | 0.717 | 0.002 | 0.000 |
| Integer natural (copy) | 0.655 | 0.628 | 0.215 | 0.000 |
| Full grid (natural + controlled diagnostic) | 0.701 | 0.878 | 0.136 | 0.000 |
| Integer controlled (OOD diagnostic) | 0.683 | 0.889 | 0.061 | 0.000 |

**Table 1: Mean NMSE by corpus.** Averages are over 16 initial phases and all cells in
each row; lower is better. Controlled rows are out-of-distribution diagnostics, not the
primary natural benchmark. The task-aware reference is privileged, not a neutral
baseline; its NMSE is at machine precision on this noiseless class, so the column is an
exact reference rather than a fitted model.

Two patterns stand out. First, no model solves the full controlled grid; the full-grid
means are 0.70 for TimesFM, 0.88 for Chronos-Bolt, and 0.14 for Timestral. Second, the
ordering is not uniform across subsets: Timestral is strongest overall, while the gap
between TimesFM and Chronos-Bolt depends on the band and advance. On fractional natural
cells the means are 0.16, 0.72, and 0.002. These cross-model numbers are behavioral
replications only; we do not interpret them as architecture or training comparisons.

We additionally decomposed high-error cells into out-of-band, gain, phase, and
anisotropic components; no single correction explains all failing cells. Appendix C gives
the derivation and checks.

## 4. Geometry, Information, and Use

We now restrict the internal analysis to TimesFM 2.5. The question is whether the model
fails to represent band and phase, or represents them and fails to forecast from them.

### 4.1 The input is not the bottleneck; average format quality declines with depth

A pure tone has an exact two-dimensional phase representation: varying phase traces a
circle in a cosine/sine plane. At each natural band, we fit

$$
h(\phi)=c+a\cos\phi+b\sin\phi
$$

on the eight even phases and evaluate the fit on the eight odd phases. This is a
pre-specified ring test, not an unrestricted manifold fit.

At `p0`, the ring is near-exact at every band: held-out $R^2$ is 0.994--0.9996. A p0
within-band reader using the same even/odd split also beats the model's in-band error on
60/60 bands, so the input path is not the bottleneck for this task.

At `p20`, ring $R^2$ ranges from 0.384 to 0.999. Average quality declines with depth, but
the trend is not monotone: the p20 median (0.975) is slightly above p15 (0.964), and p20
is better than p15 on 37/60 bands. The useful description is polarization: p20 remains
near-exact on working bands and is severely distorted on failing bands. Across the 60
natural bands, p20 ring $R^2$ and NMSE have Spearman correlation

$$
\rho=-0.820,\qquad 95\%\ \text{block-bootstrap CI }[-0.891,-0.660].
$$

The association is descriptive, not causal localization.

### 4.2 The information outlives the format; a coarse shared code is recoverable

Ring quality does not exhaust the information in a state. At `p20`, we train readers on
the even phases and test on the odd phases. The reader predicts the target phasor
$\hat z$, and we synthesize the 32-step waveform

$$
\hat y(\tau)=\Re\left[\hat z\,e^{i2\pi b\tau/32}\right].
$$

A probe synthesized in the target band has zero out-of-band error by construction, while
model NMSE includes out-of-band leakage. We therefore compare reader NMSE with model
in-band error `E_in`, not with total NMSE.

The best of ring/PCA2/PCA4 beats `E_in` on 60/60 bands, but the individual readers do not:
ring and PCA2 each fail at b=1 (59/60), where PCA4 wins by a negligible margin under
matched phases. All three are upper bounds: each is trained per band and implicitly knows
the band. This establishes that phase information is present, not that a single readout
can use it.

To test sharing, we pool one ridge reader across bands and hold out contiguous blocks of
10 bands. It beats the model's `E_in` on 17 of 60 held-out bands overall, but that
aggregate mixes two regimes. On the 11 failing natural bands, the pooled reader wins
11/11 (median NMSE 0.330 vs model `E_in` 0.849; shuffle control 1.012). On the 24 working
bands (model NMSE < 0.05), it wins 0/24 (median 0.576 vs 0.013): the model is far more
precise where it succeeds. A coarse shared linear phase code therefore exists, but it is
not precise enough to replace the model on working bands. The 17/60 aggregate is not
evidence against sharing; it reflects the model's precision on working bands. This is a
Branch A outcome. The reader still uses the known band `b` to synthesize the waveform, so
it tests a shared phase/amplitude code, not a band-free decoder.

![Figure 3](../../experiments/2_representation/figs/figure3.png)

**Figure 3: Geometry, readers, and local use.** (a) Held-out ring $R^2$ by band and layer.
(b) p20 ring $R^2$ against natural NMSE; orange marks integer bands, blue fractional
bands. (c) Reader NMSE against model in-band error; orange, light orange, and green are
the within-band ring, PCA2, and PCA4 readers; blue is the pooled held-out-band reader.
The dashed line is $y=x$.

### 4.3 The head is locally responsive, but local sensitivity is not a simple correlate of failure

We perturb the final-block last token along radial and tangential directions of each
band's fitted ring, with magnitudes $\epsilon\in\{0.01,0.05,0.1\}$ times the ring radius.
The directions and the $R^2$ covariate now use the same even-phase fit. Random in-plane,
random full-state, and plane-normal directions are controls. Baseline and zero-hook
forecasts match the deployed path exactly.

At $\epsilon=0.05$, the 20 tested bands have median absolute radial gain 1.005 and
median absolute tangent phase response 1.003. Nineteen of 20 bands are close to unit, but
the exception matters: b15, the worst p20 ring, has a tangent-phase response of -0.690.
The association with p20 ring $R^2$ is not positive ($\rho=-0.60$ for radial gain and
$-0.40$ for tangent phase), but it is driven by b15 and is underpowered at n=20.

This is a negative localization result, not proof that local sensitivity is irrelevant. A
near-unit derivative means that the head can apply a ring-aligned direction that is
supplied to it; it does not mean that the model produced the correct direction or that
the baseline forecast is accurate. The head is not locally blind, but local response does
not provide a simple band-level explanation of failure. A direct test of the off-ring
component is more informative: a least-squares harmonic filter on all 16 phases reduces
natural mean NMSE from 0.284 to 0.279, improves 60/60 bands and 11/11 failing bands, while
a random removal of the same norm worsens to 0.329. The median removed component is 0.144
of the ring radius. Off-ring distortion is therefore a real but partial contributor: after
filtering, the failures remain (Appendix D).

### 4.4 Synthesis: a band-local representation gap

Taken together, the measurements rule out the simplest failure stories. The input is not
the bottleneck: p0 rings and a p0 reader are intact. Information is not absent: a coarse
shared phasor code beats the model at every failing band. The head is not locally
disconnected: most ring-direction edits are near unit, with b15 as an explicit exception.
Removing the off-ring p20 component improves every failing band, but modestly; failures
remain after filtering.

This is consistent with a **band-local representation gap** upstream of an intact local
head. The model's p20 state carries a distorted phase format, and the head transmits it:
after off-ring filtering the forecast improves, but the remaining gain/phase error is still
on the ring. We do not identify the layer where the distortion is introduced, and we test
only natural continuation and one checkpoint.

This conclusion is scoped to TimesFM 2.5. We do not claim a universal TSFM mechanism, a
circuit, or a repair.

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
to connect residual composition, phase geometry, phasor readers, and local response
on the same natural grid. Ring geometry supplies an additional measurement beyond
probe accuracy, while interventions test a specific local response rather than claiming
a complete mechanism.

## 6. Discussion and Conclusion

We studied an elementary forecasting function class in which the target is an exact phase
rotation. TimesFM 2.5 succeeds across much of this class but fails at structured subsets
of frequencies. The failure is not explained by missing input: tokenizer phase rings are
near-exact at every natural band. It is also not explained by a dead final readout:
ring-direction perturbations are near unit on most tested bands, with b15 as an
exception. What distinguishes the failing bands is better described as a band-local distortion of
the retained phase format: a coarse reader pooled across held-out bands beats the model at
every failing band, and removing the p20 off-ring component improves every failing band.

This is consistent with a **band-local representation gap** upstream of an intact local
head. The model retains the information and a locally responsive head, but its p20 phase
format is distorted, and off-ring filtering improves without repairing the forecast. We
do not identify where the distortion enters, and we avoid claiming a circuit or a repair.

The absence of a repair delimits the result rather than completing a mechanism story.
Our diagnostic chain nevertheless provides actionable measurements: performance maps
instead of only averages, a reader scored in the same NMSE units as the model, a held-out
band test that distinguishes shared from band-local codes, and a local perturbation test
that separates a missing head response from a failure to select or organize the available
information.

Controlled generative tasks should complement, not replace, real-world benchmarks.
Benchmarks measure practical performance across heterogeneous data; controlled tasks
expose local generalization structure and support targeted negative controls. Combining
the two may help identify which training distributions, architectures, or objectives
produce robust function-class generalization rather than isolated successes.

## Limitations

This study evaluates a deliberately narrow function class and does not claim that
pure-tone errors dominate real-world forecast quality. The internal geometry, reader, and
intervention analyses use a single checkpoint, TimesFM 2.5. We do not establish that these
results generalize to other TSFMs, architectures, or training recipes; the cross-model
behavior in Table 1 is descriptive only. The controlled $\Delta$ grid is an
out-of-distribution diagnostic, not the primary natural benchmark.

Reader conclusions are restricted to the tested states, targets, model path, and splits.
Within-band readers are trained per band and are upper bounds. The pooled reader is one
linear, non-band-conditioned readout with contiguous held-out blocks. It reveals a coarse
shared code but is not precise enough to replace the model on working bands; it does not
exhaust nonlinear or band-conditioned codes.
A reader output contains only the target band, so we compare it with model in-band error,
not total NMSE. Successful decoding does not establish model use.

Interventions are local derivative measurements at the final block. Most responses are
near unit, but b15 is a counterexample; they show that the head can act on an externally
supplied ring direction, not that the model produced the correct direction. They do not
identify upstream computation or exclude band-specific lookup mappings, and they are not
a repair.

The residual analysis in Appendix C describes waveform errors rather than necessarily
distinct computations. Current stimuli have fixed amplitude, so amplitude encoding and
radial responses to input-power changes remain untested. A complete calibration experiment
must also account for out-of-band error rather than evaluating only target-band gain and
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
descriptive cut. Among the 11 natural failures, gain dominates at 7 bands and phase at 4;
out-of-band error never dominates. The components vary across bands, and no single
output-space correction explains all high-error cells. These checks are descriptive and
are not used to fit a correction.

## Appendix D: Off-ring filtering

If the p20 format were the only missing piece, removing its off-ring component should
improve the forecast. We fit `c + a cos φ + b sin φ` by least squares on all 16 phases,
replace each state by its fitted value at its own phase, and rerun the deployed head. The
phase labels are already used for the fit, so this adds no information.

Natural mean NMSE drops from 0.284 to 0.279. All 60 bands improve, including all 11 failing
bands; the largest improvement is 0.024. A random removal with the same per-state norm
worsens mean NMSE to 0.329. The median removed component is 0.144 of the ring radius.

The effect is real but small: off-ring distortion contributes to failure, but filtering
does not repair it. The remaining error is consistent with an on-ring gain/phase error.
This is a diagnostic edit, not a repair.
