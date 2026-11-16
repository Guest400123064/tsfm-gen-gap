> **Archived:** This is an earlier blog version with superseded 141/150/19-band numbers.
> The current draft is [`docs/blog/README.md`](../README.md).

# Time Series Foundation Models Struggle on Circle Maps

## Abstract

Sine waves are among the simplest time series we can generate. They are noiseless,
stationary, and governed by an exact rule: advance the phase, and the next window is
determined. They are also building blocks of much more complicated signals. It therefore
seems reasonable to expect a strong time series foundation model to continue them
effortlessly.

We found that this expectation is only partly correct. Using TimesFM 2.5 as a detailed
case study, with behavioral checks on Chronos-Bolt and Timestral, we observed broad but
incomplete generalization over a simple family of phase rotations. Successful and failing
frequencies are interleaved rather than separated by a clean boundary. The failures also
do not share one waveform-level signature: some lose energy, others rotate to the wrong
phase, and others leak energy outside the target frequency.

Following this failure into the model revealed a more interesting picture. Internal phase
geometry is often distorted where forecasts fail, yet predictive information remains
decodable, including in earlier layers and after removing cases solvable by copying.
Direct perturbations show that the forecast head responds to these internal directions,
but its response varies substantially across frequencies. The problem is therefore not a
binary distinction between learning and not learning. It looks more like generalization
with holes.

We present this as a diagnostic journey rather than a repair. More broadly, we argue that
small, fully controlled function classes are useful measurement instruments: they expose
structure that aggregate benchmark scores cannot show, and they give us a sharper way to
study what generalization actually means.

## 1. Introduction: A Forecast That Should Be Easy

Time series foundation models are increasingly evaluated on large, diverse benchmarks and
deployed in settings where their forecasts inform real decisions. Their appeal is clear:
a single pretrained model should adapt to new series without task-specific training.

But an aggregate score can hide a surprisingly elementary failure.

Consider a pure sinusoid. There is no observation noise, no missing data, no regime
change, and no complicated seasonal decomposition. Given the frequency and the current
phase, the future is exactly determined. If a model has learned a general rule for this
function class, it should work throughout the class—not only at a few convenient
frequencies.

That is not what we observed. TimesFM 2.5, Chronos-Bolt, and Timestral all exhibit
substantial failures on pure-tone continuation. We use TimesFM 2.5 for the internal
analysis because a fixed checkpoint gives us a well-defined forecast path to inspect. The
other two models serve as behavioral replication, not as a controlled comparison of
architectures or training recipes.

The rest of this post follows the questions in the order we asked them:

1. Where does the model fail on this simple function class?
2. What do the failed forecasts actually get wrong?
3. What happened to the internal representation of phase and frequency?
4. Is the missing information merely absent, or present but not used correctly?

The answers do not produce a fix. They do, however, turn a vague failure into a precise
set of generalization gaps.

## 2. The Trivial Task and Its Non-trivial Failures

### 2.1 A patch is the natural unit of analysis

Patch-based forecasters do not consume an isolated stream of scalar values. They divide
the context into windows and construct computations at patch boundaries. We therefore
measure frequency in **cycles per patch**, denoted by `b`, rather than only in cycles per
second or per sample.

Each patch contains 32 samples. For patch `j` and within-patch time `τ`, our input is

```text
x_j(τ) = sqrt(2) cos(2πbτ/32 + φ0 + jΔ),    j = 0, ..., 15.
```

Here `φ0` is the initial phase and `Δ` is the phase advance between consecutive patches.
The model receives 16 patches, or 512 samples, and forecasts the next 32 samples.

For natural sinusoidal continuation,

```text
Δ = 2πb  (mod 2π).
```

This choice makes the underlying computation especially transparent. If we represent a
patch by its harmonic phasor `z_j`, the next patch is simply

```text
z_{j+1} = exp(iΔ) z_j.
```

In other words, the target is a rotation on a circle. The sufficient statistics are the
band, the current phase, and the phase advance: `(b, φj, Δ)`.

There is also an exact symbolic predictor. Project two consecutive patches onto the
cosine/sine basis at the true band, obtaining `z_{j-1}` and `z_j`. Their ratio gives the
phase advance, and the next phasor is

```text
ẑ_{j+1} = (z_j / z_{j-1}) z_j.
```

Reconstructing the waveform from this rotated phasor gives the exact forecast. For
integer bands, the projection is the corresponding DFT coefficient. For fractional
bands, we use least-squares harmonic projection rather than pretending a single DFT bin
is exact. If the band is unknown, it can be selected from a candidate set by harmonic
projection energy. This oracle is trivial compared with a foundation model, which is
precisely why it is useful.

### 2.2 Natural continuation hides an important ambiguity

At an integer band, natural continuation advances by a multiple of `2π`. Consecutive
patches are therefore identical: the correct forecast can be obtained by copying the last
patch. A successful prediction at such a band does not, by itself, show that the model
has learned frequency-conditioned rotation.

To separate copying from rotation, we independently control `b` and `Δ`. The controlled
task still has an exact target, but the advance need not equal the natural advance of the
sinusoid. In particular, non-zero advances at integer bands require a genuine phase
rotation rather than repetition.

Our discovery sweep covers 141 bands from 1.0 to 15.0 in steps of 0.1, 20 advances evenly
spaced around the circle, and 16 initial phases. Downstream analyses use one shared grid:
all 15 integer bands plus four fixed near-integer contrasts, with the same advances and
phases. These analysis bands were not selected according to forecast quality.

### 2.3 Success is broad, but full of holes

We summarize target-band behavior using energy retention `r` and phasor error `Δk`.
Retention measures how much target-frequency energy survives in the forecast; phasor
error combines gain and phase mistakes. Neither statistic alone describes the whole
waveform.

At natural advance, 99 of 141 cells have `r ≥ 0.5`, but only 59 satisfy both `r ≥ 0.5`
and `Δk ≤ 0.2`. These thresholds are descriptive cuts, not a claim about a natural
boundary between success and failure.

The more important observation is the pattern. Frequency matters, but there is no simple
monotonic boundary. Integer status matters, but it is not a sufficient explanation either.
Band 5 fails while nearby band 5.3 works; band 7 fails while the higher band 8 works. A
single story such as “high frequencies are harder” or “integer bands are memorized”
cannot account for these contrasts.

This is our first reason to describe the result as **generalization with holes**. The
model has learned a great deal about the function class, but success at one point does
not imply success at its neighbors.

### 2.4 The residual is not one kind of error

Before looking inside the model, we asked a simpler question: what is actually wrong with
the output waveform?

Let `z` and `ẑ` be the exact least-squares target-band phasors of the target and forecast.
Write

```text
khat = ẑ / z,    g = |khat|,    ψ = arg(khat).
```

After normalizing by target energy, total error decomposes as

```text
E_total = E_in + E_out
E_in    = E_gain + E_phase + E_aniso

E_gain  = (g - 1)²
E_phase = 2g(1 - cos ψ).
```

`E_out` is energy outside the target band. `E_aniso` is the signed in-band remainder after
accounting for gain and phase; despite the surrounding energy notation, it is not itself
a non-negative energy. The full derivation is less important than the diagnostic
separation: a forecast can have the right frequency but the wrong amplitude, the wrong
phase, or additional structure that no target-band phase correction can remove.

The failures are heterogeneous. At band 5, phase error is the largest component, although
gain and out-of-band error are also substantial. At band 7, gain error dominates instead.
Across controlled advances, the mixture changes with both band and advance. There is no
single residual signature to repair.

This decomposition also sets a boundary on simplistic remediation. Correcting the
forecast's target-band phasor can change gain and phase, but it cannot remove `E_out` by
construction. A better target-band coefficient need not be a better full waveform.

We now had a taxonomy of errors, but not an explanation. The natural next question was
whether the internal state still contained the geometry needed to perform the rotation.

## 3. The Shape of the Waves Inside the Model

### 3.1 From output errors to internal geometry

A pure tone has an exact two-dimensional harmonic description. As its phase moves around
the circle, an ideal representation should trace a ring in a corresponding plane. This
does not prove that a trained network must use such a representation, but it gives us a
concrete geometry to look for.

We call the tokenizer output `p0` and the final transformer block `p20`. At each band, we
vary the initial phase and inspect the resulting last-token states. Instead of fitting a
flexible manifold and discovering a circle because the fitter allows one, we construct
the expected harmonic plane from only three landmark phases: 0, 4, and 8. We then
evaluate the fit on all remaining phases.

At `p0`, the rings are consistently well formed: median ring `R²` is 0.995, with a minimum
of 0.968. At `p20`, the picture is less uniform. The median is still high at 0.954, but
the minimum drops to -1.241. Ring quality is also strongly associated with natural
forecast retention across the shared analysis bands.

Different frequencies occupy different planes, although these planes are not perfectly
orthogonal. The ring's radius measures its geometric scale. Because all of our stimuli
have unit power, however, these experiments do **not** establish how signal amplitude is
encoded. The controlled evidence here concerns phase and frequency, not amplitude
generalization.

The ring result initially suggests a tidy explanation: the representation is distorted,
so the forecast fails. But a distorted ring is not the same as missing information.

### 3.2 Distorted geometry can retain predictive information

To test whether the state still contains the target, we compared the landmark ring with
PCA-based probes. At bands 5 and 7, for example, the final-block ring fits are only 0.386
and 0.221, while four-dimensional PCA probes predict the target phasor with `R²` values
of 0.998 and 0.955.

This dissociation matters. A clean two-dimensional circle is one way to organize the
information, but it is not the only way to retain it. Information can survive in a
higher-dimensional or less regularly organized state.

We then ran a more systematic decoding study across the shared 19-band grid. The probes
use last-token states from `p0`, `p5`, `p10`, `p15`, and `p20`, so that the final block is
not the only place we look.

The train/test splits determine what each probe is allowed to demonstrate:

- **Phase probes** leave out one wrapped actual last-patch phase. They test phase
  availability rather than memorization of an initial-phase label.
- **Advance probes** leave out one advance within each band. Because neighboring advances
  remain in training, this tests dense local interpolation, not extrapolation to a new
  range.
- **Target-phasor probes** use the same held-out advance split and predict the true next
  window, testing information beyond the current input state.
- **Integer-band controls** remove `Δ = 0` from target probing, so natural copy cases
  cannot inflate the result.
- **Frequency probes** hold out phases and, separately, entire bands to test whether a
  shared frequency code transfers.

All probes include mean-prediction and fixed-seed target-shuffle controls. Scaling,
dimensionality reduction, and regression are fit on training rows. These are deliberately
specific measurements: a successful linear probe shows availability to that probe, not
that the model itself uses the information.

Target information remains decodable throughout the tested states. Across bands, final
block target `R²` ranges from 0.469 to 0.953. At `p5`, the range is 0.349 to 0.966.
Removing copy cases at integer bands still leaves mean target `R²` of 0.783 at `p20`.
Advance decoding is less uniform in the final block, while it is comparatively strong at
`p5`; we therefore cannot claim that the final readout creates all of the relevant
information, or that we have located the exact layer where rotation is computed.

The picture is now less like “the model lost the signal” and more like “the model retains
different pieces of the signal without consistently turning them into the right forecast.”

### 3.3 Can we intervene on these directions?

Decodability is not causation. A probe can read a direction that the forecast head
ignores. Our final step was therefore to perturb the internal state directly.

At each band, we add radial or tangential vectors to the final-block last token and rerun
the deployed forecast head. Radial edits change the state's scale; tangential edits move
it along the local ring direction. We test three perturbation magnitudes and include
random in-plane, random full-state, and plane-normal controls. We also verify that the
baseline and zero-hook paths reproduce the unmodified forecast exactly.

At well-learned bands, the local response is close to what the geometry suggests: radial
edits primarily change gain, and tangential edits primarily rotate phase. But the
response is not uniform. At band 6 it is compressed and includes a tangent-to-phase cross
term. Band 14 has substantial cross terms, and band 15 has a strongly negative
tangent-to-phase response. Random controls produce much smaller mean responses.

These interventions establish a local causal connection between state directions and
forecast changes. They do not identify a circuit, prove a global rotation algorithm, or
rule out band-specific lookup behavior. Most importantly, they do not provide a general
calibration rule. A correction estimated at one band cannot be assumed to transfer to
another, and a target-band improvement can still leave out-of-band error untouched.

So remediation is not completely hopeless—the head is demonstrably responsive—but the
obvious geometric fix is not sufficient. The representation and readout appear to be
entangled in a band-dependent way that our current measurements do not resolve.

## 4. What This Adds to Existing Work

Failure on synthetic periodic signals is not itself new, and broader studies of zero-shot
blind spots have documented wider collections of failure modes. Our goal is different:
rather than cataloguing many tasks, we choose one tiny function class and follow a single
failure from behavior to residual structure, representation, information, and local
causal response.

Likewise, the distinction between decodability and use is well established in
interpretability research. The value here is not claiming that distinction for the first
time. It is showing how sharply it can appear within a minimal forecasting problem, and
how much its geometry and local response vary across neighboring points of the same
function class.

This narrower design also changes what a negative result can tell us. We are not merely
reporting that a model performs poorly. We can say where the holes are, which waveform
errors occur, what information survives them, and which internal directions still affect
the forecast.

## 5. Conclusion: Generalization Is Not Binary

We started with a forecasting task that seemed close to trivial. It led to a sequence of
increasingly specific observations:

1. Pure-tone generalization is broad but incomplete, with no clean frequency or integer
   boundary.
2. The failures have heterogeneous gain, phase, and out-of-band residual structure.
3. Distorted internal rings often accompany failure, but distorted geometry does not mean
   that predictive information is absent.
4. Target information remains decodable across layers and after copy controls.
5. Local interventions affect forecasts, but their direction and gain vary by band.

None of these steps supplies a repair. Together, they replace “the model cannot
generalize” with a more useful statement: **the model has generalized substantial
structure, but the resulting function has holes**.

We think this is a reason to use small generative tasks more deliberately, not to abandon
large real-world benchmarks. Benchmarks remain essential for measuring practical
performance. Controlled tasks serve a different purpose: they let us independently vary
the sufficient statistics, construct exact targets and oracles, design meaningful negative
controls, and connect output errors to internal computations.

For time series foundation models, this suggests a complementary evaluation methodology:
report structured performance maps alongside aggregate scores, distinguish information
availability from forecast use, and study local generalization within known function
classes rather than treating generalization as a single binary property. Such diagnostics
may eventually inform better training distributions and model design. For now, their
immediate value is simpler—they show us exactly where our strongest models still do not
know what to do.

## Limitations

This is a controlled function-class study, not evidence that pure-tone errors dominate
real-world forecasting performance. TimesFM 2.5 is the main internal case study; the
other models provide behavioral replication under different deployment settings, not a
controlled architecture comparison.

Our decoding results are specific to the tested states, probe families, grid, and
held-out splits. Dense leave-one-advance-out interpolation is not out-of-range
extrapolation, and probe failure would not prove that nonlinear information is absent.
Interventions are local edits at the final block, not a complete causal circuit or a
training-mechanism explanation.

The residual taxonomy describes waveform errors, not necessarily distinct computations.
All main stimuli have fixed amplitude, so amplitude encoding remains untested. Finally,
a minimal toy model trained on only two bands can reproduce sparse-support failure
without transfer to held-out bands, but this does not establish that the same training
support or mechanism caused TimesFM's behavior.
