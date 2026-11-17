# Generalizing with Holes

### What a controlled function class reveals about time series foundation models

**Status.** This top-level README is an earlier narrative and artifact map. It is
superseded by [`docs/blog/README.md`](docs/blog/README.md); the LaTeX source is updated, but its PDF is not rebuilt. Numerical claims below are retained for provenance only; the current behavior,
residual, geometry, reader, and intervention artifacts are the ones listed in the
experiment groups.

## Abstract

What does it mean for a time series foundation model to learn a simple forecasting rule?
Aggregate benchmarks cannot distinguish a rule that works throughout a function class from
one that works only in scattered parts of it. We study this question through an elementary
task: continue a pure tone by applying a phase rotation to the most recent patch. The exact
rule is known, and its frequency, phase, and phase advance can be varied independently.

Using TimesFM 2.5 as our main case study, we find successful and unsuccessful forecasts
interleaved across frequencies. The failures do not have one common output signature:
amplitude, phase, and out-of-band errors vary across cases. This leads us from behavior to
representation. The exact predictor has a natural circular geometry; in the model, distorted
circular structure is associated with failure, yet a separate readout can often recover the
target even when the forecast is wrong. The relevant information is not confined to the final
layer, and it remains decodable after controls that rule out simple copying.

A local intervention then shows that the forecast head still responds to directions suggested
by this geometry, but its response changes across regimes. A small calibration does not
restore the rule. The result is neither generalization nor its complete absence: it is partial,
structured implementation of a simple function class. More broadly, controlled generative
tasks provide a way to see failure modes that aggregate benchmark scores cannot resolve.

## 1. A question about function classes, not one checkpoint

A forecasting model can perform well on average without implementing the same rule everywhere
we expect that rule to apply. Real-world benchmarks are essential for measuring practical
performance, but their aggregate scores compress many regimes into one number. They are not
designed to tell us whether a model has learned a simple function class or only parts of its
support.

We use a minimal case in which the expected computation can be stated exactly. Divide the
input into patches of 32 samples. Patch $j$ is

```text
x_j(tau) = sqrt(2) cos(2*pi*b*tau/32 + phi_0 + j*Delta).
```

Here $b$ is the frequency in cycles per patch, $\phi_0$ sets the initial phase, and $\Delta$
is the phase advance between patches. If the last input patch has phasor $z_T$, the next patch
has phasor

```text
z_target = exp(i*Delta) z_T.
```

The target is therefore a rotation of a circular state. Frequency determines the waveform;
phase determines the current point on the circle; advance determines the rotation to apply.

This task gives us three independent controls. It also exposes a confound that a natural
continuation experiment alone would miss. Natural continuation has
$\Delta=2\pi b\pmod{2\pi}$. At integer $b$, $\Delta=0$, so the correct answer is simply a copy
of the last patch. To study rotation rather than copying, we evaluate a 20-point advance grid,
$\Delta=0,0.1\pi,\ldots,1.9\pi$, in addition to natural continuation.

TimesFM 2.5 is the main case study because a fixed checkpoint lets us connect behavior,
internal states, and interventions. The question is not whether this particular model is good
or bad. A 19-band census with Chronos-Bolt and Timestral checks whether the behavioral
phenomenon is unique to one checkpoint; it does not imply that the three models share an
internal mechanism.

## 2. The first observation: success has holes

If the model implemented the rotation rule throughout the tested class, changing frequency or
phase should not selectively destroy the forecast. That is not what we observe.

We sweep 141 frequencies from 1.0 to 15.0, 20 advances, and 16 initial phases, using context
512 and horizon 32. At natural continuation, median energy retention is 0.718 and median
relative phasor error is 0.227. These summaries conceal the important structure: 99 of 141
bands retain at least half the target-band energy, but only 59 also have phasor error at most
0.2. The exact count depends on the cutoff, so we treat failure as a descriptive region, not a
sharp binary boundary.

The pattern is not simply that high frequencies fail or that integer frequencies fail. Those
variables are associated with performance, but neighboring and interleaved cases break any
simple ordering. A frequency can fail while a nearby fractional frequency works; a higher
frequency can work after a lower one fails. On the smaller census, 9/19 natural records pass
the retention cutoff for TimesFM 2.5, 6/19 for Chronos-Bolt, and 13/19 for Timestral. We use
this only as behavioral replication.

Controlled advances make the holes within a band visible as well. Natural success does not
imply success at another advance. At fractional frequencies, asking for $\Delta=0$ often
produces poor forecasts rather than an easy copy. Across 180 controlled band–advance cells,
the model has lower total error than the analytic copy predictor in 146, so copy is not a
sufficient account of its behavior.

The first conclusion is deliberately modest: on this simple function class, generalization is
non-uniform. The useful question is no longer whether the model “can continue a sine wave,”
but what changes between the parts of the class that work and those that do not.

## 3. Looking inside the error before looking inside the model

A natural first hypothesis is collapse: perhaps failing forecasts lose the target oscillation
in the same way. We test this at the waveform level before assigning any meaning to hidden
states.

For each forecast, we project both prediction and target onto the exact cosine/sine basis at
the stimulus frequency. This is a least-squares projection, not a DFT-bin measurement, and it
works for fractional frequencies. After normalization by target energy, the decomposition is

```text
E_total = E_gain + E_phase + E_aniso + E_out.
```

Gain and phase describe error within the target oscillation. Out-of-band energy describes what
a target-frequency phasor correction cannot change. The anisotropy remainder is signed; it is
not an energy and is small in the canonical cases.

The failures do not share one signature. Among the ten natural failures, gain dominates in six
and phase dominates in three; the remaining case is nearly tied. Some forecasts retain the
oscillation but point it in the wrong direction, while others attenuate it, and out-of-band
error coexists with both patterns.

This step changes the investigation. If all failures were the same output collapse, a single
missing feature or readout defect would be an attractive explanation. Instead, the residual
analysis tells us to look for a family of regime-dependent failures. It also gives us a precise
way to evaluate any later intervention: improving one component need not repair the whole
waveform.

## 4. Why geometry becomes the next question

The task itself suggests a representation. An exact finite-state predictor of a pure tone can
be written as a rotation on a two-dimensional invariant subspace. If the model organizes its
state in this way, varying phase should trace a ring, and advancing the forecast should
correspond to movement around it.

This is a hypothesis about organization, not an assumption that every successful network must
use a ring. We therefore measure it. Across a 150-band, 32-phase sweep, tokenizer states fit a
harmonic ring almost perfectly. Final-block states are often ring-like too, but their geometry
is much less regular in some failing regions. Across 19 natural bands, final-block ring fit and
forecast retention have Spearman correlation 0.912.

That association is useful because it connects the internal organization to the behavioral
map. It is not a causal result: a distorted ring could be a cause, a consequence, or a parallel
description of the same regime.

It is also not the whole representation story. A fold-safe four-component readout retains high
capacity at several failing bands even when the harmonic ring fit is poor. Geometry and
information content can dissociate. A distorted ring need not destroy the information needed
by another readout, and a good-looking ring need not show that the forecast head uses it.

## 5. Following the information through the model

The geometry result leaves a sharper question: when a forecast fails, is the information needed
to construct the target absent, or merely unused by the actual forecast computation?

We answer this with held-out probes, keeping the targets and splits tied to the function class:

- **Phase probes** predict the last-input phase with leave-one-phase-out splits. They test
  phase availability.
- **Advance probes** predict $[\cos\Delta,\sin\Delta]$ with leave-one-advance-out splits. They
  test interpolation between neighboring advances on the fixed grid, not extrapolation to a
  new range.
- **Target probes** predict the true next-window phasor with the same advance split. They test
  information about the required output, not just the current input state.
- **Frequency probes** test both held-out phases and leave-one-band-out transfer. The latter
  fails, especially late in the model, so we do not claim a generally transferable linear
  frequency code.

At the final block, linear target probes remain positive across all nine probe bands,
including failing ones. But integer natural continuation is copy, so a target probe evaluated
only there would not establish rotation information. We therefore remove $\Delta=0$ for integer
bands and hold out each of the remaining 19 advances. The target remains decodable: mean
copy-controlled $R^2$ is 0.813 at the final block, with per-band values from 0.646 to 0.946 and
negative shuffle controls.

We then repeat the linear probes at intermediate blocks. The final block is not where this
information first appears. Advance decoding is already strong by block 5, and direct target
decoding is available there as well. The tokenizer alone does not solve these linear probes.
This negative control matters: the final-state result is not just an artifact of probing an
easy input copy.

None of these observations says that the model uses the probed code. They establish a narrower
and more useful fact: failed forecasts can coexist with accessible information about the
required transformation. The gap cannot be described as a simple loss of all task-relevant
structure.

## 6. From observation to intervention

Decodability cannot tell us whether the forecast head responds to the geometry we measured. We
therefore perturb the final-block state along the fitted radial and tangential directions and
measure changes in forecast amplitude and phase. Random in-plane, random full-state, and
plane-normal perturbations provide controls; unmodified and zero-vector paths establish the
baseline.

At working bands, radial perturbations primarily change gain and tangential perturbations
primarily change phase, as the ring picture suggests. But the intervention does not reveal a
uniform readout mechanism. Some failing bands have compressed responses, one has strong
cross-response between gain and phase, and others retain near-unit or amplified responses.
Random full-state and plane-normal controls have absolute mean response below 0.038 across the
eight-band run.

The supported claim is local: the head is not disconnected from the fitted ring directions, and
its response depends on the regime. Continuous response is not evidence against band-specific
lookup mappings, and a local perturbation is not a causal account of the whole network.

A bounded two-parameter calibration makes the same point at the level of repair. It does not
recover the rotation. In some cases an unbounded diagnostic improves one residual component
while worsening another; in others, shuffled targets or random corrections perform similarly.
We treat calibration as a boundary on this particular local explanation, not as evidence that
no intervention could work.

## 7. What a toy model does—and does not—reproduce

The appendix uses a small transformer to ask whether sparse frequency support alone produces
the same phenomenon. The toy trains only at frequencies 4 and 8, but samples phase and
per-patch advance broadly. This design prevents natural integer copying from being a training
shortcut.

Across three seeds, the toy learns accurate rotations at its training frequencies throughout
the advance grid, but fails to transfer them to held-out frequencies. Its failure boundary
therefore coincides with training support. TimesFM instead has interleaved successes and
failures within the tested range.

The toy is a boundary condition, not a mechanistic replica. It shows that broad rotation can be
learned on sparse support in a minimal architecture, and that support-limited transfer failure
is possible without reproducing the foundation model's pattern. It does not identify TimesFM's
training distribution, learning dynamics, or computation.

## 8. The broader lesson

The value of this task is not that pure tones resemble every real-world forecasting problem.
It is that the task makes failure measurable at the resolution of a known function class.

Independent control of frequency, phase, and advance lets us move through a connected sequence
of questions:

1. Where does the function work?
2. What kind of waveform error appears where it fails?
3. What internal geometry accompanies those regimes?
4. Is the required information accessible, and can it be separated from copying?
5. Does the forecast computation respond to the suggested geometry?

Aggregate benchmarks cannot answer these questions because they do not expose the relevant
coordinates. Controlled generative tasks should complement those benchmarks, not replace them.
For practitioners, the immediate lesson is that strong average performance does not imply
uniform competence on even an elementary periodic stratum. For model analysis, the useful
object is not a single success label but a map of behavior, residuals, representation, and
local response.

## 9. Scope and claim boundaries

- TimesFM 2.5 is the main case study, not the object of a universal model ranking. The
  cross-model census is behavioral and limited to 19 bands.
- Pure tones are a controlled instrument. The results do not estimate real-world forecast
  accuracy.
- Failure cutoffs are descriptive. “Generalizing with holes” names a non-uniform response over
  a function class; it is not a training-dynamics claim.
- Residual decomposition and geometry associations are descriptive. Out-of-band energy is not
  a bound on arbitrary hidden-state interventions.
- Probe results depend on the state, probe family, stimulus distribution, and split. PCA,
  scaling, and ridge fitting use training-fold rows, but outer-fold PCA/scaling are not refit
  during inner alpha selection. Probe scores are therefore descriptive.
- Decodability is not model use. Local response is not a causal circuit, and neither probes nor
  interventions exclude band-specific lookup mappings.
- The toy does not reproduce TimesFM's interleaved failure pattern and is not evidence for a
  shared mechanism.

## Conclusion

A simple forecasting rule can be implemented in pieces. In our main case study, successful and
failed regimes are interleaved, their residual errors differ, and distorted geometry coexists
with decodable target information and local head responsiveness. This is why “does the model
generalize?” is too coarse a question. The more informative answer is a map of where the rule
works, what remains when it fails, and which parts of the computation still respond.

The contribution of this negative result is that measurement process: a controlled function
class and a connected diagnostic path from behavior to intervention.

## Artifacts and reproduction

The build order is behavior → residual → representation; representation reads the
behavior sweep and the residual decomposition for model `E_in`.

| Narrative step | Experiment group | Main artifacts |
|---|---|---|
| Behavioral holes | `experiments/0_failure/` | `sweep.json`, `forecasts.npz`, `reference.json` |
| Residual anatomy | `experiments/1_residual/` | `decomposition.json` |
| Geometry, information, use | `experiments/2_representation/` | `states.npz`, `geometry.json`, `readout.json`, `intervention.json` |
| Toy and alternative explanations | `experiments/3_appendix/` | `toy.json`, `spectral.json`, `aliasing.json` |

```bash
make -C experiments/0_failure
make -C experiments/1_residual
make -C experiments/2_representation
make -C experiments/3_appendix

.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

Each group README documents its data generator, train/test splits, probe targets, controls,
and claim boundaries. Shared model and analysis code is in `src/gap/`.
`experiments/_archive/` is local reference material and is not used as paper evidence.
