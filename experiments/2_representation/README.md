# Group 2 — representation

## TLDR

`p20` ring distortion is strongly associated with forecast failure, but high capacity
and held-out decoding persist at failing bands. Last-patch phase, advance, and the true
next-window phasor are linearly decodable at all nine tested bands, already from `p5`.
These probes show decodability, not model use, and do not locate where the rotation is
computed.

The canonical eight-band intervention is complete. The head responds to fitted-ring
directions with band-dependent gain; b6 is a clear exception, where the response matrix is
not diagonal. Random full-state and plane-normal controls stay below `0.038` in absolute
mean response.

## What this group tests

- `geometry.py`: 150 bands, 32 phases, harmonic ring fits on held-out phases.
- `capacity.py`: `p0`/`p20` landmark and fold-safe PCA2/PCA4 capacity contrast.
- `decoding.py`: nine bands x 20 advances x 16 phases on the deployed running-stat
  revin path, including `p0/p5/p10/p15/p20` layer probes.
- `intervene.py`: `p20` radial/tangential perturbation on the eight maintained bands,
  with random-direction controls and baseline consistency checks.
- `calibrate.py`: bounded two-parameter ring-plane calibration diagnostic.
- `phase_advance_geometry.py`: at b4, compare p0/p5/p10/p15/p20 rings across fixed
  phase advances, holding either the target phase or the last-patch phase fixed.

## Data generation and stimulus semantics

Every maintained stimulus is a pure tone

```text
x_j(tau) = sqrt(2) * cos(2*pi*b*tau/32 + phi_0 + j*Delta),   tau = 0..31.
```

`b` is the band in cycles per 32 samples, `j = 0..15` indexes the 16 patches in a
512-sample context, and `phi_0` is the phase of patch 0. The model sees one context of
512 samples and is asked for the next 32 samples. All contexts are generated in
`src/gap/data.py`; no real-world series are used in this group.

- `phase_advance_contexts` fixes `(b, Delta, phi_0)`. The target next window is the
  analytic continuation with the same `b` and an additional per-patch advance `Delta`.
  Its complex coefficient is `z_target = sqrt(2) * exp(i*(phi_0 + 16*Delta))`, and the
  last input patch has phase `phi_0 + 15*Delta`.
- `Delta = 2*pi*b (mod 2*pi)` is the **natural** continuation: the per-patch advance of
  a continuous tone. For integer `b` this is `Delta = 0`; for `b=5.3` and `b=10.3` it
  is `0.6*pi`, which is on the 20-point grid.
- `Delta = 0` is **repeated-patch copy**, not a rotation. At integer bands it coincides
  with natural continuation, so an integer-band probe that includes `Delta=0` can be
  solved by copying the input. The nonnatural target summary excludes exactly that cell.
- Any other `Delta` is **nonnatural**: the input still has band `b`, but patches advance
  by a rate that does not correspond to that band's continuous continuation.
- `pure_tone_contexts` is used by geometry, capacity, and intervention. It has one
  advance equal to the band's natural continuation; those experiments therefore probe
  natural continuation only.
- The 20 advances are `0, pi/10, ..., 19*pi/10`. They are a fixed dense grid, not a
  random sample.

The 20-advance grid is essential precisely because integer natural continuation is copy.
A probe evaluated only at natural continuation cannot distinguish rotation information
from input copying.

## Probe targets and folds

All probes read the last-token state on the deployed revin path and use the existing
`src/gap/probe.py` stack. No parallel probe framework is introduced.

| target | construction | fold | what it tests |
|---|---|---|---|
| phase | `[cos(last input phase), sin(last input phase)]` | leave-one-phase-out within band (16 folds x 20 advances) | phase availability |
| advance | `[cos Delta, sin Delta]` | leave-one-advance-out within band (20 folds x 16 phases) | dense/local `Delta` interpolation |
| true target | true next-window coefficient `[Re z, Im z]` | leave-one-advance-out within band | target information beyond the current state |
| frequency | `[b, 0]` | held-out phase and leave-one-band-out | shared band decodability and transfer |
| nonnatural target | true target on integer bands with `Delta=0` removed | leave-one-advance-out on the remaining 19 advances | target information that cannot be copy |

`Delta` probes use leave-one-advance-out, so neighboring advances remain in training.
They test dense interpolation on this fixed grid, not sparse-grid or out-of-range
extrapolation. Phase probes test availability only; they do not imply use by the head.

The nonnatural target summary is reported per layer for the integer bands
`4,5,6,7,8,10,15`, with `n_rows = 19*16 = 304` and `Delta=0` excluded. It is a copy
control for target decoding, not a new training protocol and not evidence of
generalization to unseen advances. Fractional bands are not included because their
natural `Delta` is nonzero and not a copy cell.

## Preprocessing, ridge, and inner-CV limitation

`probe.cv_probe` uses only training-fold rows for preprocessing and fitting:

- optional PCA basis is fitted on the outer training fold;
- feature mean/scale and target mean are fitted on the outer training fold;
- ridge `alpha` is selected by grouped inner CV whose groups match the outer fold unit
  (advance for `Delta`/target probes, phase for phase probes, band for the
  leave-one-band-out frequency split);
- quadratic probes use degree-2 features after train-fold PCA with maximum rank 16.

Known limitation: the outer-fold PCA and scaling are computed once and are **not**
refit inside each inner-fold alpha search. There is no test-row leakage, but the inner
CV does not see the preprocessing variability of a fully nested pipeline. Treat all
scores as descriptive held-out `R^2` under this fixed protocol.

## Controls

Each probe family has two controls:

- **mean**: predicts the training-fold target mean (expected `R^2 <= 0`).
- **shuffle**: one fixed-seed permutation of the target, fitted with the same protocol.

A positive score is only meaningful relative to both controls. Quadratic probes are
negative controls under this implementation (they often underperform linear), not
evidence that nonlinear information is absent. The integer nonnatural summary uses a
separate fixed shuffle seed and reports `shuffle_r2` alongside each score.

## Layer capture and convention

`backends.capture_timesfm_layers` captures last-token states:

- `p0` is the tokenizer output;
- `pN` for `N >= 1` is the output of the 1-indexed transformer block `N`;
- `p5 = stacked_xf[4]`, `p10 = stacked_xf[9]`, `p15 = stacked_xf[14]`,
  `p20 = stacked_xf[19]` (final block).

`decoding.py` captures `p0,p5,p10,p15,p20` in one forward pass with `full_layers=(0,20)`.
Only `p0` and `p20` keep every token, because token differences are defined there and
the original `p0`/`p20` protocol is unchanged. Intermediate layers keep only the last
token to bound memory.

The script fails fast if any of the following disagree: corpus rows, target rows, key
rows, phase rows, per-layer state rows, token count (`512/32 = 16`), target/fold length,
or the contiguous 320-row block for each band. These assertions protect fold alignment;
they do not make the probes causal.

## Geometry and capacity (existing artifacts)

`p20` harmonic ring `R^2` is 0.426 at b5, 0.205 at b6, 0.252 at b7, and `-1.033` at
b15. Working bands are much more regular: 0.992 at b4, 0.995 at b8, and 0.981 at b5.3.
Across 19 natural bands, ring `R^2` and retention have Spearman `rho=0.912`.

Geometry and capacity diverge. `p20` PCA4 target `R^2` is 0.999 at b5 and 0.969 at b7;
PCA2 is 0.962 and 0.702. A distorted ring can keep high variance capacity. These
numbers come from `outputs/geometry.json` and `outputs/capacity.json`.

## Decoding

Selected bands; the full nine-band table is in `outputs/decoding.json`:

| band | phase linear | advance linear | target linear | target quadratic |
|---|---:|---:|---:|---:|
| 4 | 0.999 | 0.778 | 0.925 | 0.817 |
| 5 | 0.999 | 0.650 | 0.695 | -1.650 |
| 5.3 | 1.000 | 0.517 | 0.692 | 0.655 |
| 7 | 0.999 | 0.835 | 0.821 | -0.809 |
| 8 | 1.000 | 0.911 | 0.953 | 0.857 |
| 10.3 | 0.999 | 0.813 | 0.763 | 0.514 |

`p20` linear phase decoding is `0.995–1.000`; linear advance is `0.517–0.911`; direct
linear target decoding is `0.602–0.953`. The quadratic probe is worse at all nine bands,
with negative target scores at b5/b6/b7/b15 (`-1.650/-3.759/-0.809/-6.461`) and a largest
most negative shuffle score of `-0.4145`. It is a negative control, not a nonlinear-recovery test.

Linear token differences never improve advance decoding. Quadratic differences are
positive at 8/9 bands and beat `p20` quadratic at 5/9; the `p0` difference reaches
`0.999` at b5.3 and b10.3. This is band-specific nonlinear decodability, not a
consistent improvement. Token differences are retained only for `p0` and `p20`.

Frequency held-out-phase `R^2` is `0.615` (`p0`) and `0.537` (`p20`). Leave-one-band-out
is `0.341` and `0.024`. The shared linear frequency probe therefore does not transfer to
a held-out band, especially at `p20`. This is a probe-level negative result, not proof
that no transferable frequency code exists.

### Layer robustness and the integer nonnatural target

Linear advance and true-target decoding across layers (range over the nine bands):

| state | advance linear `R^2` | target linear `R^2` |
|---|---|---:|
| `p0` | -0.251 to -0.108 | -0.507 to -0.107 |
| `p5` | 0.857 to 0.966 | 0.652 to 0.950 |
| `p10` | 0.831 to 0.959 | 0.597 to 0.947 |
| `p15` | 0.849 to 0.933 | 0.588 to 0.950 |
| `p20` | 0.517 to 0.911 | 0.602 to 0.953 |

The tokenizer output is not linearly informative about either target under this protocol. By `p5`, both are
strongly decodable, and the score does not improve monotonically to `p20`. Information is
therefore not created only at the final readout. This does not locate the computation of
the rotation, and decodability is not model use.

The integer nonnatural target summary removes `Delta=0`, so it cannot be solved by
copying the input. It uses seven integer bands (`4,5,6,7,8,10,15`), 19 advances, and 16
phases (`n_rows=304` per band). Mean unweighted linear `R^2` across bands is `-0.110` for
`p0`, `0.871` for `p5`, `0.854` for `p10`, `0.849` for `p15`, and `0.813` for `p20`.

| band | `p20` `R^2` | `p20` shuffle |
|---|---:|---:|
| 4 | 0.869 | -0.148 |
| 5 | 0.853 | -0.093 |
| 6 | 0.754 | -0.073 |
| 7 | 0.871 | -0.101 |
| 8 | 0.946 | -0.088 |
| 10 | 0.646 | -0.092 |
| 15 | 0.755 | -0.079 |

The copy control therefore leaves the qualitative conclusion unchanged: true-target
information is linearly present, but that is evidence about the state, not about use. It
is also not generalization to unseen advances, because each fold leaves out one advance
while the other 18 remain in training.

## Intervention design

`intervene.py` adds a perturbation to the `p20` last token and reruns the deployed head:

```text
delta = eps * ring_radius * unit_direction
```

- eight bands: working `4,5.3,8`; failing `5,6,7,8.9,10`;
- 16 natural-continuation phases;
- `eps` in `{0.01, 0.05, 0.1}` ring radii, central differences `(plus - minus)/(2 eps)`;
- fitted-ring radial and tangential directions;
- random in-plane, random full-state, and plane-normal controls at `eps=0.05`;
- response matrix maps radial/tangent perturbations to `Delta log|z|` and `Delta arg z`.

Control seeds are `seed + round(1000*band)`, so a band's random controls do not change
when bands are reordered or when another band is added. `args.seed` remains the run-level
seed.

Sanity checks are preserved and fail the run on mismatch: the unmodified
`forecast_with_state_delta` path must match `backends.forecast` within `1e-4`, and a
zero-vector hook must match the unmodified path within `1e-5`.

The canonical `outputs/intervention.json` covers all eight bands. At `eps=0.05` the
response matrix `(radial_gain, radial_phase, tangent_gain, tangent_phase)` is:

| band | radial gain | radial phase | tangent gain | tangent phase |
|---|---:|---:|---:|---:|
| 4 | 0.996 | 0.003 | -0.001 | 0.998 |
| 5 | 0.982 | -0.039 | 0.023 | 0.968 |
| 5.3 | 1.005 | 0.003 | -0.003 | 1.005 |
| 6 | 0.375 | -0.030 | 0.330 | 0.302 |
| 7 | 0.727 | 0.059 | -0.032 | 0.738 |
| 8 | 1.005 | 0.000 | 0.000 | 1.009 |
| 8.9 | 1.033 | 0.092 | -0.110 | 1.034 |
| 10 | 1.038 | 0.017 | 0.015 | 1.107 |

The response is band-dependent, not uniformly diagonal. Working bands 4, 5.3, and 8 are
close to a rotation-consistent diagonal. b6 is the strongest counterexample: radial gain
drops to `0.375`, tangential gain is `0.330`, and tangential phase is `0.302`, so the
matrix is far from diagonal. b7 is compressed (`0.727`, `0.738`); b8.9 carries
off-diagonal terms near `0.09`--`0.11`, and b10 has tangential phase `1.107`. Random full-state and plane-normal controls have
absolute mean response below `0.038` across the eight bands. The unmodified path and a
zero-vector hook match with maximum difference `0`.

### Claim boundary for intervention

The intervention supports only a local statement: the forecast head still responds to
fitted-ring directions, with band-dependent gain. It does not establish a causal circuit,
a universal head, algorithmic generalization, or a repair. Continuous response also does
not exclude band-specific lookup mappings. Natural-continuation scope is explicit; the
intervention is not tested across the 20 advances.

## Calibration design (diagnostic, existing artifact)

Two parameters `(alpha, beta)` move the `p20` state along the fitted radial and tangent
directions. The objective is waveform MSE on eight even phases; evaluation is on the
eight odd phases. `landmark3` uses phases `(0,4,8)` and is analytically equivalent to
`all8` here. `bound=0.1` is the bounded local test; `bound=0` is the unbounded
linearized diagnostic and is not a proposed repair. Controls are a norm-matched random
correction, a shuffled training target, and a per-test-phase oracle.

At b5 the unbounded fit lowers MSE by rephasing while reducing retention; the local fit
hits the `(-0.1,-0.1)` corner and is not target-specific (shuffled targets reach the same
corner). At b7 the unbounded fit raises retention but out-of-band energy rises from
`0.105` to `0.230`; the local fit is small and a random correction is nearly as good.
A local two-parameter calibration therefore does not repair the failure. Scope: natural
continuation, 16 phases, four bands (`5.3,4,5,7`), not tested across advances or on the
eight-band set. These numbers come from `outputs/calibration.json` and
`outputs/calibration_bound01.json`; `outputs/calibration_gain.json` is a legacy
two-band (`6,10`) extension and is not a maintained Makefile output.

## Claim boundaries

- Decodability is not model use. Only direct intervention supports local causal response.
- A distorted `p20` ring and high probe capacity can coexist; that is a divergence of
  geometry, capacity, and behaviour, not a mechanism claim.
- Probe scores are tied to the fixed advance grid, the nine bands, and the documented
  fold protocol.
- The nonnatural target control guards against copy at integer bands; it does not make
  the probe an out-of-distribution generalization test.
- The intervention is a local perturbation study on natural continuation, not an
  algorithmic repair and not proof that no fix exists.
- The intervention response is band-specific and not uniformly diagonal; b6 is an
  explicit counterexample.

## Figures and artifact map

| script | artifact | figure |
|---|---|---|
| `geometry.py` | `outputs/geometry.json` | `figs/geometry.png` |
| `capacity.py` | `outputs/capacity.json` | `figs/capacity.png` |
| `decoding.py` | `outputs/decoding.json` | `figs/decoding.png`, `figs/layers.png` |
| `intervene.py` | `outputs/intervention.json` | `figs/intervention.png` |
| `calibrate.py` | `outputs/calibration.json`, `outputs/calibration_bound01.json` | none |
| `phase_advance_geometry.py` | `outputs/phase_advance_geometry.json` | `figs/phase_advance_geometry.png` |

Maintained outputs are exactly the paths above. `intervention_b8.json`,
`intervention_b89.json`, and `intervention_gain.json` are legacy one-off subset
diagnostics; they are not produced by the Makefile and are not paper evidence.
`outputs/decoding.json` and `outputs/intervention.json` contain the layer/nonnatural fields
and the canonical eight-band matrices cited above.

![Geometry](figs/geometry.png)

*Orange points mark natural `r<0.5` from the failure group. Ring distortion and plane
continuity are descriptive; they do not show forecast use or causation.*

![Capacity](figs/capacity.png)

*Open orange circles mark `model_r<0.5`. High probe capacity at low retention shows that
decodability and forecast success can diverge, not that the forecast head uses the code.*

![Decoding](figs/decoding.png)

*Compare `p20` linear/quadratic bars with `p0`, mean, and shuffle controls on dense/local
leave-one-`Delta`-out interpolation. Positive held-out `R^2` supports decodability only;
open triangles annotate `p0` `R^2<-2`. Full nine-band results are in the JSON.*

![Layers](figs/layers.png)

*Linear advance and true-target `R^2` for `p0,p5,p10,p15,p20`. Information is already
present at `p5`; the profile does not identify where the rotation is computed.*

![Intervention](figs/intervention.png)

*Canonical eight-band `eps=0.05` response matrices. Rows: radial/tangent; columns:
`Delta log|z|`/`Delta arg z`; values are central differences. The response is
band-dependent, and b6 is not diagonal.*

## How to run

```bash
cd experiments/2_representation
make checkpoints     # download google/timesfm-2.5-200m-pytorch
make                 # geometry, capacity, decoding (+ layers.png), intervention
make intervention    # canonical eight-band intervention only
make calibration     # unbounded and bound=0.1 calibration diagnostics
make clean
```

`make` runs TimesFM inference and is expensive. Checkpoint
`google/timesfm-2.5-200m-pytorch`, context/horizon 512/32, seed 0. The default
intervention bands are `4 5 5.3 6 7 8 8.9 10`. All figures are 300 dpi PNG under
`figs/`; all metrics are JSON under `outputs/`.
