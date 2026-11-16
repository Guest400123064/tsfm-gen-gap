# Time Series Foundation Models Struggle on Circle Maps

## Abstract

Time series foundation models achieve strong aggregate performance, but aggregate
evaluation can conceal structured failures on elementary function classes. We study
pure-tone continuation, a noiseless task in which each target patch is an exact phase
rotation of the previous patch. Using TimesFM 2.5 as the main case study and
Chronos-Bolt and Timestral as behavioral replications, we find broad but incomplete
generalization: successful and failing frequencies are interleaved. Internal analysis of
TimesFM 2.5 shows that the input is not the bottleneck: tokenizer phase rings are
near-exact at every natural band. By the final block, ring quality is polarized, and p20
ring quality is strongly associated with forecast error. A coarse phasor reader trained on
other bands still beats the model's in-band error at every failing band, while the model
is more precise at working bands. Local ring-direction perturbations remain near unit on
most tested bands, and removing the off-ring component improves every failing band but
only modestly. We describe this as a band-local representation gap upstream of an intact
local head, not a missing code or a disconnected readout. We do not identify a repair or a
circuit; controlled generative tasks expose structure that aggregate scores conceal.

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
Fourth, local ring-direction edits are near unit on most tested bands, and removing the
`p20` off-ring component improves every failing band without repairing it.

The resulting picture is narrower than either “the model generalizes” or “the model lacks
the information.” The failure is a band-local representation gap upstream of a locally
responsive head. We do not identify the layer where the distortion enters, propose a
repair, or claim a universal TSFM mechanism. Controlled phase advances are used as an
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

### 4.1 The input survives; the p20 format does not

A pure tone has an exact two-dimensional phase representation. At each natural band, we fit

$$
h(\phi)=c+a\cos\phi+b\sin\phi
$$

on the eight even phases and evaluate on the eight odd phases. At `p0`, held-out $R^2$ is
0.994--0.9996; a p0 within-band reader using the same split also beats the model's in-band
error on 60/60 bands. The input path is therefore not the bottleneck for this task.

At `p20`, ring $R^2$ ranges from 0.384 to 0.999. Average quality declines with depth, but
the trend is not monotone: the p20 median (0.975) is slightly above p15 (0.964), and p20
is better than p15 on 37/60 bands. The useful description is polarization: p20 is
near-exact on working bands and severely distorted on failing bands. Across the 60 natural
bands, p20 ring $R^2$ and NMSE have Spearman correlation

$$
\rho=-0.820,\qquad 95\%\ \text{block-bootstrap CI }[-0.891,-0.660].
$$

This is a descriptive association. It locates the degradation downstream of `p0`, not at
the tokenizer or input normalization.

![Figure 2](../../experiments/2_representation/figs/figure3.png)

**Figure 2: Geometry, readers, and failure.** (a) Held-out ring $R^2$ by band and layer.
(b) p20 ring $R^2$ against natural NMSE; orange is integer, blue fractional. (c) Reader
NMSE against model in-band error; within-band ring, PCA2, and PCA4 are orange/light
orange/green; pooled held-out-band reader is blue. The dashed line is $y=x$.

### 4.2 A coarse shared code beats the model where it fails

Ring quality does not exhaust the information in a state. At `p20`, readers are trained on
even phases and tested on odd phases. The reader predicts the target phasor $\hat z$, and
we synthesize

$$
\hat y(\tau)=\Re\left[\hat z\,e^{i2\pi b\tau/32}\right].
$$

The synthesized probe has zero out-of-band energy by construction, while model NMSE
includes out-of-band leakage. We therefore compare reader NMSE with model in-band error
`E_in`, not total NMSE.

The best of ring/PCA2/PCA4 beats `E_in` on 60/60 bands, but the individual readers do not:
ring and PCA2 each fail at b=1 (59/60), where PCA4 wins by a negligible margin under
matched phases. These readers are upper bounds because each is trained per band.

To test sharing, one ridge reader is pooled across bands and tested on contiguous blocks
of 10 held-out bands. It beats the model's `E_in` on 17/60 bands overall, but that
aggregate mixes regimes. On the 11 failing natural bands it wins 11/11 (median NMSE 0.330
vs model `E_in` 0.849; shuffle control 1.012). On the 24 working bands (model NMSE < 0.05)
it wins 0/24 (0.576 vs 0.013): the model is far more precise where it succeeds. A coarse
shared linear phase code therefore exists, but it is not precise enough to replace the
model on working bands. This is Branch A; the 17/60 aggregate is not evidence against
sharing. The reader still uses the known band `b` for synthesis, so it tests a shared
phase/amplitude code, not a band-free decoder.

### 4.3 The head is locally intact; the distortion is upstream

We perturb the final-block last token along radial and tangential directions of each
band's fitted ring, at magnitudes $\epsilon\in\{0.01,0.05,0.1\}$ times the ring radius.
Random in-plane, full-state, and plane-normal directions are controls; baseline and
zero-hook paths match exactly.

At $\epsilon=0.05$, the 20 tested bands have median absolute radial gain 1.005 and median
absolute tangent phase response 1.003. Nineteen of 20 bands are near unit; b15 is the
exception, with tangent-phase response -0.690. The association with p20 ring $R^2$ is not
positive ($\rho=-0.60$ for radial gain and $-0.40$ for tangent phase), but it is driven by
b15 and is underpowered at n=20. A near-unit derivative means the head can apply a
ring-aligned direction supplied to it; it does not mean the model produced the correct
direction or that the baseline forecast is accurate.

A direct test of the format is more informative. We fit the harmonic ring on all 16 phases,
replace each `p20` state by its fitted value at its own phase, and rerun the head. Natural
mean NMSE drops from 0.284 to 0.279; all 60 bands and all 11 failing bands improve, while a
random removal of the same norm worsens to 0.329. The median removed component is 0.144 of
the ring radius. Off-ring distortion is therefore a real but partial contributor: after
filtering, the failures remain. The remaining error is consistent with an on-ring
gain/phase error (Appendix E).

### 4.4 Synthesis: a band-local representation gap

The evidence rules out the simplest failure stories. The input is intact; a coarse shared
phasor code is recoverable; the head is locally responsive; and off-ring filtering helps
every failing band. What remains is a band-local representation gap upstream of the head:
the p20 phase format is distorted, and the head transmits that distortion. Filtering the
off-ring component improves the forecast without repairing it, while the remaining error
stays on the ring.

We do not identify the layer where the distortion enters, measure model use directly, or
claim a circuit or a repair. The claim is scoped to TimesFM 2.5 and natural continuation.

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
edits are near unit at 19/20 bands. The distinguishing signal is a distorted p20 phase
format, which the head transmits; off-ring filtering improves every failing band but does
not repair the forecast.

We describe this as a band-local representation gap upstream of an intact local head. It
is compatible with the residual structure in Appendix C, where gain or phase error
dominates every natural failure. It does not identify a layer, a circuit, or a repair.
Controlled tasks such as this complement real-world benchmarks by exposing local
generalization structure and supporting targeted negative controls.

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
exclude band-specific lookup mappings. Off-ring filtering is a diagnostic edit with a
small effect, not a repair. Current stimuli have fixed amplitude, so amplitude encoding
and radial responses to input-power changes remain untested.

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
out-of-band error never dominates. The components vary across bands, and no single
output-space correction explains all high-error cells. These checks are descriptive and
are not used to fit a correction.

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

The effect is real but small: off-ring distortion contributes to failure, but filtering
does not repair it. The remaining error is consistent with an on-ring gain/phase error.
This is a diagnostic edit, not a repair.

![Figure E1](../../experiments/2_representation/figs/reprojection.png)

**Figure E1: Off-ring filtering.** Baseline versus filtered NMSE; grey crosses are the
random same-norm control. Points below the dashed line improve.
