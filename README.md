# Time Series Foundation Models Generalize with Holes on Circle Rotations

### Structured, non-uniform, partial function-class generalization in a controlled rotation task

**Status**: 4-page workshop paper (AI4TS @ AAAI-27; anonymous during review). The LaTeX
source is `docs/paper/AnonymousSubmission2027.tex`; this README is the canonical manuscript
and artifact map.

## Notation

- Scalars and scalar functions are italic: $b$, $k$, $h$, $r$, $R^2$. Vectors are bold
  italic lowercase: $\mathbf{x}_j$, $\mathbf{h}_j$. Matrices and linear maps are bold
  uppercase: $\mathbf{W}$, $\mathbf{J}$.
- The tokenizer output for a patch is `p0`. The last-block output is `p20`. Intermediate
  block outputs are `p5`, `p10`, and `p15` (1-indexed transformer blocks). Names are
  lowercase everywhere, including figure labels and tables.
- $b$ is frequency in cycles per patch. Each patch has $k=32$ samples.
- $\Delta$ is the total phase advance from one input patch to the next, in radians.
  Natural continuation has $\Delta=2\pi b \pmod{2\pi}$. The special case $\Delta=0$
  repeats the last input patch.
- $r$ is retention: forecast energy at the target frequency divided by clean-target
  energy. The complex ratio is $\hat k=\hat z/z$, so $r=|\hat k|^2$, and
  $\Delta k=|\hat k-1|$ includes amplitude and phase error.
- $E_{\mathrm{gain}}$, $E_{\mathrm{phase}}$, and $E_{\mathrm{out}}$ are non-negative
  normalized residual energies. $E_{\mathrm{aniso}}$ is a signed in-band residual left
  after gain and phase; it is not an energy.
- A band is **failing** when $r<0.5$ at natural continuation. This is a descriptive
  label, not a preregistered threshold; Section 2 reports its sensitivity.

## Abstract

Pure-tone continuation is a simple test of context-conditioned forecasting: the next patch
is a phase rotation of the last patch. We ask whether TimesFM 2.5 implements that rule on
a dense controlled lattice of 141 bands, 20 per-patch advances, and 16 phases, with a
19-band cross-model census for behavioral replication. Natural continuation is strongly
band-dependent. Integer and fractional bands both contain successes and failures, but
frequency and integer status are associated with failure without determining it. At
failing bands, `p20` phase rings are often distorted, yet phase and target-phasor
information remain linearly decodable under held-out splits, already at `p5`;
decodability does not show model use. An exact full-waveform decomposition splits the error into gain, phase, signed
anisotropy, and out-of-band parts. Most failing bands are gain-dominated, while b5, b6.5,
and b13 are phase-dominated. The forecast head remains locally responsive to fitted-ring
directions with band-dependent gain, but bounded two-parameter calibration does not
recover the rotation. The contribution is a diagnostic account of structured, non-uniform,
partial function-class generalization, not a causal circuit or a repair.

## 1. Failure identification

### 1.1 Task and stimuli

Let $\mathbf{x}_j \in \mathbb{R}^k$, $k=32$, be the $j$-th input patch:

```text
x_j(tau) = sqrt(2) cos(2*pi*b*tau/32 + phi_0 + j*Delta)
```

The target is the next $h=32$ samples. Its first phasor is
$z_{T+1}=e^{i\Delta}z_T$, where $z_T$ is the last input-patch phasor. The input statistics
that determine this target are $(b,\phi_T,\Delta)$.

TimesFM 2.5 has input patch 32 and output patch 128. The evaluated target is the first
quarter of its native output patch. Context is 512 samples (16 patches).

The 20-advance grid is essential. For integer $b$, natural continuation has $\Delta=0$,
so the target is a copy of the last input patch; natural continuation alone cannot
separate rotation from copying. The grid is
$\Delta=0,0.1\pi,\ldots,1.9\pi$, and nonnatural advances supply the contrast. It is dense
and local: it tests interpolation between neighboring advances, not sparse or out-of-range
extrapolation.

### 1.2 Protocol

`experiments/0_failure` contains two experiments:

- A cross-model census on 19 bands with 16 phases.
- A dense TimesFM 2.5 sweep with context 512, horizon 32, 141 bands
  (`1.0,1.1,...,15.0`), 20 advances, and 16 phases.

Every one-decimal band has its natural advance on the grid, so natural records are
extracted from their grid cells. Each cell stores mean and standard deviation of $r$ and
$\Delta k$, complex mean $\hat{k}$, phase error and scatter, and normalized waveform MSE.
The copy baseline is analytic: $r=1$ and $\Delta k=|e^{i\Delta}-1|$.

### 1.3 Results

Across 141 natural records, median $r=0.718$, median $\Delta k=0.227$, and median waveform
MSE is $0.0697$. At the descriptive cuts, 99/141 records have $r\geq0.5$ and 59/141 have
$\Delta k\leq0.2$. A total of 59/141 pass both. The joint count is cut-sensitive:

| $\Delta k$ cut | Pass $r\geq0.5$ and $\Delta k\leq$ cut |
|---|---:|
| 0.1 | 36 |
| 0.2 | 59 |
| 0.3 | 87 |

With $r\geq0.8$ and $\Delta k\leq0.2$, 52/141 pass. The counts show broad but incomplete
success; they do not define a natural boundary.

Frequency and integer status are associated with failure, but neither determines it.
Fractional bands pass $r\geq0.5$ in 93/126 cases; integer bands pass in 6/15 (Fisher exact
$p=0.014$). Band index correlates with retention (Spearman $\rho=-0.546$) and with
$\Delta k$ ($\rho=+0.568$). There are clear exceptions, including b5 versus b5.3 and b7
versus b8.

| band | natural $\Delta/\pi$ | $r$ | $\Delta k$ | waveform MSE |
|---|---:|---:|---:|---:|
| 4 | 0 | 1.015 | 0.013 | 0.00039 |
| 5 | 0 | 0.135 | 1.309 | 2.06990 |
| 5.3 | 0.6 | 0.992 | 0.019 | 0.00157 |
| 7 | 0 | 0.124 | 0.751 | 0.67373 |
| 8 | 0 | 0.996 | 0.005 | 0.00007 |
| 10.3 | 0.6 | 0.943 | 0.105 | 0.01925 |

At copy stimuli ($\Delta=0$) on fractional bands, median $r=0.305$ and median
$\Delta k=1.119$, so the model does not copy the last patch in general. Across the 180
controlled band--advance cells, model total error is below the analytic copy predictor in
146 cells. Natural success does not imply a correct response at other advances: at b8,
phase energy rises from $0.00002$ at natural continuation to $2.57142$ at $\Delta=0.9\pi$.

The cross-model census is behavioral replication only: 9/19 natural records reach
$r\geq0.5$ for TimesFM 2.5, 6/19 for Chronos-Bolt, and 13/19 for Timestral. It does not
identify a shared mechanism or make one checkpoint's internals universal.

**Core conclusion.** TimesFM 2.5 does not reliably implement this elementary rotation
family. Failure is associated with frequency and integer status, but neither determines
success, and the failure set is interleaved rather than ordered by band.

## 2. Residual structure

`experiments/1_residual` decomposes each 32-sample residual with a per-window
least-squares projection onto the target-band basis. For each window,

```text
E_total = E_in + E_out
E_in    = E_gain + E_phase + E_aniso
```

Here $E_{\mathrm{gain}}=(g-1)^2$ and $E_{\mathrm{phase}}=2g(1-\cos\psi)$ for complex ratio
$g e^{i\psi}$. $E_{\mathrm{aniso}}$ is the signed in-band residual after gain and phase;
it can be negative. All energies are normalized by target energy before aggregation.

Pass A covers 19 natural bands and 32 phases. Pass B covers nine bands, 20 advances, and
16 phases. Pass B reproduces Section 1 totals within $8.73\times10^{-8}$; the first 16
Pass A phases agree within $3.77\times10^{-8}$. The copy predictor is the last input
patch, passed through the same projector.

| band | total | gain | phase | anisotropy residual | out of band |
|---|---:|---:|---:|---:|---:|
| 4 | 0.000402 | 0.000106 | 0.000133 | ~0 | 0.000163 |
| 5 | 2.070244 | 0.407363 | 1.308518 | ~0 | 0.354364 |
| 5.3 | 0.001568 | 0.000135 | 0.000369 | 0.000016 | 0.001049 |
| 7 | 0.673075 | 0.430686 | 0.137726 | ~0 | 0.104664 |
| 8 | 0.000070 | 0.000014 | 0.000018 | ~0 | 0.000038 |
| 10.3 | 0.019214 | 0.001233 | 0.010227 | 0.000038 | 0.007715 |

Failure composition is band-specific. Across the ten natural failures, gain dominates at
b6, b7, b10, b11, b14, and b15; phase dominates at b5, b6.5, and b13; b9 is nearly tied
($E_{\mathrm{gain}}=0.186902$, $E_{\mathrm{phase}}=0.189671$). A gain-dominated residual is
the common case, not the only case. Composition also changes with advance.

Out-of-band energy is the part a target-band phasor adjustment cannot reach. It is not a
bound on arbitrary hidden-state interventions. The decomposition does not identify a
repair, head causation, `R_b`, a Jacobian, or information sufficiency. The archived
`readout.py`, `rb_audit.py`, `gb_calibration.py`, and predictor files are local reference
only and are not evidence here.

**Core conclusion.** Failure has no single residual signature. Most failing bands are
gain-dominated, but phase can dominate and both components coexist with out-of-band
error. The decomposition describes the waveform error, not its hidden-state cause.

## 3. Geometry and capacity

`experiments/2_representation` contains the geometry, capacity, decoding, intervention,
and calibration analyses.

### 3.1 Geometry

The geometry sweep covers 150 bands and 32 phases. Tokenizer `p0` ring fits have median
$R^2=0.996$ and minimum $0.972$. Last-block `p20` fits have median $0.958$ and minimum
$-1.033$.

The median hides band-specific failures. `p20` harmonic $R^2$ is 0.426 at b5, 0.205 at
b6, 0.252 at b7, and $-1.033$ at b15. Working bands are much more regular: 0.992 at b4,
0.995 at b8, and 0.981 at b5.3. Across the 19 natural bands, `p20` ring $R^2$ and
retention have Spearman $\rho=0.912$. This is a descriptive association between two
quantities measured on the same checkpoint.

### 3.2 Capacity

Capacity tells a different story. `p20` PCA4 target $R^2$ is 0.999 at b5, 0.981 at b6,
0.969 at b7, and 0.942 at b15; PCA2 is 0.962, 0.721, 0.702, and 0.393. A distorted ring
can still have high variance capacity. These are readout results; neither implies that the
forecast head uses the code. Geometry, capacity, and decodability are distinct objects.

**Core conclusion.** `p20` ring distortion is strongly associated with forecast failure.
Even at failing bands, low-dimensional readout capacity remains high. Ring quality,
capacity, and model use are separate claims.

## 4. Probing, intermediate-layer robustness, intervention, and calibration

### 4.1 Probe protocol

The decoding grid uses bands 4, 5, 5.3, 6, 7, 8, 10, 10.3, and 15, with the same 20
advances and 16 phases as Section 1. It uses the deployed running-stat revin path.

- Last-patch phase: linear and quadratic probes, leave-one-phase-out within band. This
  tests phase availability only.
- Advance $[\cos\Delta,\sin\Delta]$: both probes, leave-one-advance-out. This tests dense,
  local interpolation on the fixed grid, not sparse or out-of-range extrapolation.
- True next-window phasor: direct linear and quadratic probes, leave-one-advance-out. For
  integer bands, nonnatural cells distinguish target information from copied input.
- Frequency: shared PCA-16 linear probes with held-out phases, plus a separate
  leave-one-band-out split.
- Integer nonnatural target: true target on integer bands with $\Delta=0$ removed,
  leave-one-advance-out on the remaining 19 advances. This is a copy control for target
  decoding, not a new training protocol.

The quadratic probe uses degree-2 features after train-fold PCA, with maximum rank 16.
PCA, scaling, and ridge are fit on training folds. Alpha selection uses grouped inner CV
that matches the outer phase, advance, or band unit. PCA and scaling are fit once on the
outer training fold and are not refit inside each inner fold. Every family has a
train-fold mean and a fixed-seed target-shuffle control. Quadratic probes are negative
controls under this implementation, not evidence that nonlinear information is absent.

### 4.2 Results

For `p20`, linear phase decoding has $R^2=0.995$--$1.000$ across the nine bands. Linear
advance decoding has $R^2=0.517$--$0.911$. Direct linear target-phasor decoding has
$R^2=0.602$--$0.953$. Shuffles are between $-0.133$ and $-0.045$.

Linear advance and true-target decoding by layer:

| state | advance linear $R^2$ | target linear $R^2$ |
|---|---:|---:|
| `p0` | -0.251 to -0.108 | -0.507 to -0.107 |
| `p5` | 0.857 to 0.966 | 0.652 to 0.950 |
| `p10` | 0.831 to 0.959 | 0.597 to 0.947 |
| `p15` | 0.849 to 0.933 | 0.588 to 0.950 |
| `p20` | 0.517 to 0.911 | 0.602 to 0.953 |

The tokenizer output is not linearly informative under this protocol. By `p5`, both targets are strongly
decodable, and the score is not monotone to `p20`. Information is therefore not created
only at the final readout. This does not locate where the rotation is computed.

The integer nonnatural target summary removes `Delta=0`, so it cannot be solved by
copying. It uses seven integer bands (`4,5,6,7,8,10,15`), 19 advances, and 16 phases
(`n_rows=304` per band). Mean unweighted linear $R^2$ across bands is $-0.110$ for `p0`,
$0.871$ for `p5`, $0.854$ for `p10`, $0.849$ for `p15`, and $0.813$ for `p20`. The `p20`
per-band values are `0.869, 0.853, 0.754, 0.871, 0.946, 0.646, 0.755`; shuffles are
`-0.148, -0.093, -0.073, -0.101, -0.088, -0.092, -0.079`. The copy control leaves the
qualitative conclusion unchanged: true-target information is present, but that is a
statement about the state, not about use, and it is not unseen-advance generalization
because one advance is held out while the other 19 remain in training.

The PCA-16 quadratic probe is worse than its linear counterpart at all nine bands. Four
target scores are negative: b5 $-1.650$, b6 $-3.759$, b7 $-0.809$, and b15 $-6.461$. The
most negative shuffle score is $-0.4145$. The probe is therefore a negative control.

Token differences need a separate statement. Linear differences never improve advance
decoding. Quadratic differences are positive at eight of nine bands and beat `p20`
quadratic at five. The `p0` difference reaches $R^2=0.999$ at b5.3 and b10.3. This is
band-specific nonlinear decodability, not a consistent improvement.

Frequency has two outcomes. Held-out-phase decoding is $R^2=0.615$ from `p0` and 0.537
from `p20`; shuffles are near zero. Leave-one-band-out $R^2$ is 0.341 and 0.024. The
shared linear frequency probe therefore does not transfer to a held-out band, especially
at `p20`. This is a probe-level negative result, not proof that no transferable frequency
code exists.

All probe results are limited to the tested state, probe family, distribution, and split.
They do not establish model use or complete information preservation.

### 4.3 Layer robustness and the integer nonnatural control

The layer table and copy-controlled summary in Section 4.2 carry this result. Phase and
target information is already linearly present at `p5`, not only at the final block. The
profile does not identify the computation that produces the rotation, and decodability is
not model use. The nonnatural summary is not an unseen-advance generalization test: each
fold holds out one advance while the other 18 remain in training.

### 4.4 Local intervention

The intervention adds a perturbation $\epsilon\cdot\rho\cdot u$ to the `p20` last token,
where $\rho$ is the fitted ring radius and $u$ a radial, tangential, random in-plane,
random full-state, or plane-normal direction. It uses 16 natural-continuation phases,
$\epsilon\in\{0.01,0.05,0.1\}$, and central differences. The response matrix maps radial
and tangential perturbations to $\Delta\log|z|$ and $\Delta\arg z$.

The canonical eight-band run is complete: working `4,5.3,8`; failing `5,6,7,8.9,10`. At
$\epsilon=0.05$ the response matrix `(radial_gain, radial_phase, tangent_gain,
tangent_phase)` is:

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
falls to `0.375`, tangential gain is `0.330`, and tangential phase is `0.302`. b7 is
compressed (`0.727`, `0.738`); b8.9 carries off-diagonal terms near `0.09`--`0.11`, and
b10 has tangential phase `1.107`.
Random full-state and plane-normal controls have absolute mean response below `0.038`
across all eight bands. The unmodified path and a zero-vector hook match with maximum
difference `0`.

The defensible statement is local: the forecast head still responds to fitted-ring
directions, with band-dependent gain. This argues against a locally disconnected head; it
does not establish a causal circuit, a universal head, algorithmic generalization, or a
repair. Continuous response does not exclude band-specific lookup mappings. The
intervention is tested at natural continuation only, not across the 20 advances.

### 4.5 Bounded calibration

Two parameters $(\alpha,\beta)$ move the `p20` state along the fitted radial and tangent
directions. The objective is waveform MSE on eight even phases; evaluation is on the eight
odd phases. `landmark3` uses phases `(0,4,8)` and is analytically equivalent to `all8`
here. `bound=0.1` is the bounded local test; `bound=0` is the unbounded linearized
diagnostic and is not a proposed repair. Controls are a norm-matched random correction, a
shuffled training target, and a per-test-phase oracle.

At b5 the unbounded fit lowers MSE by rephasing while reducing retention; the local fit
hits the `(-0.1,-0.1)` corner and is not target-specific (shuffled targets reach the same
corner). At b7 the unbounded fit raises retention but out-of-band energy rises from
`0.105` to `0.230`; the local fit is small and a random correction is nearly as good. A
local two-parameter calibration therefore does not repair the failure. Scope: natural
continuation, 16 phases, four bands (`5.3,4,5,7`), not tested across advances or on the
eight-band set.

**Core conclusion.** Useful predictive information remains decodable at failing bands,
and the head remains locally responsive, but neither observation amounts to model use or
a repair. The gap is not a simple absence of information.

## 5. Practical implications, scope, and conclusion

Controlled generative tasks are measurement instruments. They are not replacements for
real-world benchmarks; they complement them by exposing structure that an aggregate score
cannot. Independent control of band, phase, and advance turns one accuracy number into a
map of where a function class is implemented, where it is only approximated, and what
internal structure remains when the output is wrong. The residual and probe protocol can
be reported alongside standard scores.

For practitioners, strong aggregate performance should not be read as general competence
on a simple periodic stratum. A band-resolved check is cheap, and the advance grid is what
separates rotation from copying. For model developers, the dissociation between distorted
ring geometry, high capacity, and failed forecasts marks a diagnostic target; it does not
identify a fix.

Scope and limitations:

- The study uses pure tones and controlled per-patch rotations. It is not a benchmark
  claim.
- TimesFM 2.5 is the main model. The cross-model census is a 19-band behavioral
  replication.
- Probe claims are limited to the tested state, probe family, stimulus distribution, and
  split. The inner-CV preprocessing limitation makes them descriptive.
- A positive quadratic result would narrow a linear-probe null, not prove model use. The
  current quadratic probe is only a negative control.
- Residual decomposition and Spearman joins are descriptive. Out-of-band energy is not a
  bound on hidden-state interventions.
- The intervention response is band-specific; b6 is not diagonal. Local response is not
  algorithmic generalization, a causal circuit, or an exclusion of lookup mappings.
- The toy learns broad rotations on its training support but does not transfer them across
  bands. Its boundary coincides with the training support and does not reproduce TimesFM's
  interleaved failures.
- No checkpoint trajectories are analyzed, so no training-dynamics claim is made. No
  causal circuit is identified, and band-specific lookup mappings are not excluded.
- Appendix spectral and aliasing results are consistency checks, not complete mechanisms.

**Toy boundary condition.** A two-block transformer trained on bands `{4,8}` with uniform
random phases and broad uniform per-patch advances reaches natural retention `0.994`--
`1.014` and phasor error `0.014`--`0.033` at its training bands across three seeds. At
held-out bands `5, 5.3, 7, 10.3`, retention is only `0.0009`--`0.0177`. The toy therefore
learns broad rotations on its support but does not transfer them across bands; it is a
boundary condition for sparse-support training, not a reproduction of TimesFM's
interleaved failure pattern.

**Conclusion.** TimesFM 2.5 does not reliably implement the context-conditioned rotation
family required for elementary pure-tone continuation. The failure pattern is structured
and non-uniform: frequency and integer status are associated with failure without
determining it, residual composition varies by band, and useful internal structure is not
absent. At failing bands, `p20` rings are often distorted, yet phase, advance, and
target-phasor information remain decodable under specific held-out protocols, and the
head remains locally responsive. The model still produces large gain, phase, and
out-of-band errors. Behavioral success on some bands therefore does not show general
competence on the function class, and decodability does not show that the model uses the
information. The contribution is a reusable measurement protocol: resolve behavior by
band and advance, decompose waveform errors, and distinguish geometry, decodability, and
local response. The causal computations and training conditions behind the gap remain open.

## 6. Figures and experiment map

The paper order is failure → residual → geometry → probing/intervention → implication.
The figure order follows the paper; the build order differs (Section 7).

| Slot | Evidence | Group | Artifact |
|---|---|---|---|
| Fig. 1 | Natural and controlled continuation; canonical curves | `0_failure` | `advance_curves.png` |
| Fig. 2 | Tokenizer and last-block ring geometry | `2_representation` | `geometry.png` |
| Fig. 3 | `p0`/`p20` linear and quadratic decoding with controls | `2_representation` | `decoding.png` |
| Table 1 | Canonical natural behavior plus residual components | `0_failure`, `1_residual` | `advance.json`, `decomposition.json` |
| Appendix | Cross-model census; dense advance heatmaps | `0_failure` | `census.png`, `advance_heatmap.png` |
| Appendix | Full natural and advance residual grids | `1_residual` | `natural_residuals.png`, `advance_residuals.png` |
| Appendix | Capacity contrast | `2_representation` | `capacity.png` |
| Appendix | Layerwise advance and target decoding | `2_representation` | `layers.png` |
| Appendix | Canonical eight-band intervention response matrices | `2_representation` | `intervention.png` |
| Appendix | Spectral, aliasing, and toy controls | `3_appendix` | `spectral.png`, `aliasing.png`, `toy.png` |

Full-grid behavior, all 19 natural residual rows, and the complete nine-band advance grid
are appendix-ready. The main paper uses the canonical bands and three figures.

## 7. Reproduce

Paper order and build order are different:

- **Paper order**: failure → residual → geometry/capacity → probing/intervention →
  implication.
- **Build order**: `0_failure` → `2_representation` → `1_residual` → `3_appendix`.

`1_residual` consumes frozen artifacts from `0_failure` and `2_representation`, so it
must run after them even though it appears earlier in the paper.

```bash
make -C experiments/0_failure
make -C experiments/2_representation
make -C experiments/1_residual
make -C experiments/3_appendix

uv run pytest -q
uv run ruff check .
uv run ty check
```

The repository has four maintained experiment groups. Shared harness code is in
`src/gap/`. `experiments/_archive/` is local reference material and is intentionally
untracked. The paper source is under `docs/paper/`; related work and positioning are in
`docs/README.md` and `docs/references.md`.
