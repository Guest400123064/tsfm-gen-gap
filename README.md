# Time Series Foundation Models Struggle on Circle Maps

### Frequency generalization gaps in time series foundation models

**Status**: 4-page workshop paper (AI4TS @ AAAI-27; 4 pages + optional appendix;
anonymous during review).

## Notation

- Scalars and scalar functions are italic: $b$, $k$, $h$, $r$, $R^2$. Vectors are bold
  italic lowercase: $\mathbf{x}_j$, $\mathbf{h}_j$. Matrices and linear maps are bold
  uppercase: $\mathbf{W}$, $\mathbf{J}$.
- The tokenizer output for a patch is `p0`. The last-block output is `p20`. Both names
  are lowercase everywhere, including figure labels and tables.
- $b$ is frequency in cycles per patch. Each patch has $k=32$ samples.
- $\Delta$ is the total phase advance from one input patch to the next, in radians.
  Natural continuation has $\Delta=2\pi b \pmod{2\pi}$. The special case $\Delta=0$
  repeats the last input patch.
- $r$ is retention: forecast amplitude at the target frequency divided by clean-target
  amplitude. $\Delta k$ is the relative phasor error $|r e^{i\phi}-1|$. It includes both
  amplitude and phase error.
- $E_{\mathrm{gain}}$, $E_{\mathrm{phase}}$, and $E_{\mathrm{out}}$ are non-negative
  normalized residual energies. $E_{\mathrm{aniso}}$ is a signed in-band residual left
  after gain and phase; it is not an energy.
- In the main sweep, a band is called **failing** when $r<0.5$ at natural continuation.
  This is a descriptive label, not a preregistered threshold. Section 1 reports its
  sensitivity.

## Abstract

Pure-tone continuation is a simple test of context-conditioned forecasting. The next
patch is a phase rotation of the last patch. This report tests whether TimesFM 2.5
implements that rule. The main sweep covers 141 bands and 20 phase advances; a 19-band
cross-model census provides behavioral replication. Natural continuation is strongly
band-dependent. Integer and fractional bands both contain successes and failures, but
frequency and integer status are associated with failure. At failing bands, `p20` phase
rings are often distorted. Phase and target-phasor information nevertheless remain
linearly decodable under held-out splits. Decodability therefore does not show model use.
An exact full-waveform decomposition splits the error into gain, phase, signed
anisotropy, and out-of-band parts. Most failing bands are gain-dominated; b5, b6.5, and
b13 are phase-dominated. The results document a function-class generalization gap and
give a descriptive account of it. They do not identify a causal circuit or a repair.

## 1. Behavior

### 1.1 Task and stimuli

Let $\mathbf{x}_j \in \mathbb{R}^k$, $k=32$, be the $j$-th input patch:

```text
x_j(τ) = A cos(2π b τ/k + φ_j),    φ_j = φ_0 + jΔ.
```

The target is the next $h=32$ samples. Its first phasor is
$z_{T+1}=e^{i\Delta}z_T$, where $z_T$ is the last input-patch phasor. The input
statistics that determine this target are $(b,\phi_T,\Delta)$.

TimesFM 2.5 has input patch 32 and output patch 128. The evaluated target is the first
quarter of its native output patch.

### 1.2 Protocol

`experiments/0_failure` contains two experiments:

- A cross-model census on 19 bands with 16 phases.
- A dense TimesFM 2.5 sweep with context 512, horizon 32, 141 bands
  (`1.0,1.1,...,15.0`), 20 advances (`0,0.1π,...,1.9π`), and 16 phases.

Every one-decimal band has its natural advance on this grid, so natural records are
extracted from their grid cells. Each cell stores mean and standard deviation of $r$
and $\Delta k$, complex mean $\hat{k}$, phase error and scatter, and normalized waveform
MSE. The copy baseline is analytic: $r=1$ and $\Delta k=|e^{i\Delta}-1|$.

The canonical curves are b4, b5, b5.3, b7, b8, and b10.3. The full heatmaps are
appendix material.

### 1.3 Results

Across 141 natural records, median $r=0.718$, median $\Delta k=0.227$, and median
waveform MSE is $0.0697$. At the descriptive cuts, 99/141 records have $r\geq0.5$ and
59/141 have $\Delta k\leq0.2$. A total of 59/141 pass both.

These counts depend on the cuts:

| $\Delta k$ cut | Pass $r\geq0.5$ and $\Delta k\leq$ cut |
|---|---:|
| 0.1 | 36 |
| 0.2 | 59 |
| 0.3 | 87 |

With $r\geq0.8$ and $\Delta k\leq0.2$, 52/141 pass. The counts show broad but incomplete
success. They do not define a natural boundary.

Frequency and integer status are associated with failure, but neither determines it.
Fractional bands pass $r\geq0.5$ in 93/126 cases; integer bands pass in 6/15. Band index
correlates with retention (Spearman $\rho=-0.55$) and with $\Delta k$ ($\rho=+0.57$).
There are clear exceptions, including b5 versus b5.3 and b7 versus b8.

| band | natural $\Delta/\pi$ | $r$ | $\Delta k$ | waveform MSE |
|---|---:|---:|---:|---:|
| 4 | 0 | 1.015 | 0.013 | 0.00039 |
| 5 | 0 | 0.135 | 1.309 | 2.06990 |
| 5.3 | 0.6 | 0.992 | 0.019 | 0.00157 |
| 7 | 0 | 0.124 | 0.751 | 0.67373 |
| 8 | 0 | 0.996 | 0.005 | 0.00007 |
| 10.3 | 0.6 | 0.943 | 0.105 | 0.01925 |

At copy stimuli ($\Delta=0$) on fractional bands, median $r=0.305$ and median
$\Delta k=1.119$. The model does not copy the last patch in general.

**Core conclusion.** TimesFM 2.5 does not reliably implement this elementary rotation
family. Failure is associated with frequency and integer status, but neither determines
success.

## 2. Representation

`experiments/1_representation` contains the geometry, capacity, and decoding analyses.

### 2.1 Geometry and capacity

The geometry sweep covers 150 bands and 32 phases. Tokenizer `p0` ring fits have median
$R^2=0.996$ and minimum $0.972$. Last-block `p20` fits have median $0.958$ and minimum
$-1.033$.

The median hides band-specific failures. `p20` harmonic $R^2$ is 0.426 at b5, 0.205 at
b6, 0.252 at b7, and $-1.033$ at b15. Working bands are much more regular: 0.992 at b4,
0.995 at b8, and 0.981 at b5.3. Across the 19 natural bands, `p20` ring $R^2$ and
retention have Spearman $\rho=0.912$.

Capacity tells a different story. `p20` PCA4 target $R^2$ is 0.999 at b5 and 0.969 at
b7, while PCA2 is 0.962 and 0.702. A distorted ring can still have high variance
capacity. These are descriptive results; neither implies that the forecast head uses
the code.

### 2.2 Decoding protocol

The decoding grid uses bands 4, 5, 5.3, 6, 7, 8, 10, 10.3, and 15, with the same 20
advances and 16 phases as Section 1. It uses the deployed running-stat revin path.

- Last-patch phase: linear and quadratic probes, leave-one-phase-out within band.
- Advance $[\cos\Delta,\sin\Delta]$: both probes, leave-one-$\Delta$-out. The analysis
  compares `p0` and `p20` last tokens with $h_t-h_{t-1}$.
- True next-window phasor: direct linear and quadratic probes, leave-one-$\Delta$-out.
- Frequency: shared PCA-16 linear probes with held-out phases, and a separate
  leave-one-band-out split.

The fixed 20-point grid tests dense, local interpolation of $\Delta$. It does not test
sparse or out-of-range extrapolation.

The quadratic probe uses degree-2 features after train-fold PCA, with maximum rank 16.
PCA, scaling, and ridge are fit on training folds. Alpha selection uses grouped inner
CV that matches the outer phase, advance, or band unit. PCA and scaling are fit once on
the outer training fold and are not refit inside each inner fold. Every family has a
train-fold mean and a fixed-seed target-shuffle control.

### 2.3 Results

For `p20`, linear phase decoding has $R^2=0.995$--$1.000$ across the nine bands. Linear
advance decoding has $R^2=0.517$--$0.911$. Direct linear target-phasor decoding has
$R^2=0.602$--$0.953$.

The PCA-16 quadratic probe is worse than its linear counterpart at all nine bands.
Four target scores are negative: b5 $-1.650$, b6 $-3.759$, b7 $-0.809$, and b15
$-6.461$. The largest target-shuffle magnitude is $-0.4145$. The probe is therefore a
negative control, not evidence that nonlinear information is absent.

Token differences need a separate statement. Linear differences never improve advance
decoding. Quadratic differences are positive at eight of nine bands and beat `p20`
quadratic at five. The `p0` difference reaches $R^2=0.999$ at b5.3 and b10.3. This is
band-specific nonlinear decodability, not a consistent improvement.

Frequency has two outcomes. Held-out-phase decoding is $R^2=0.615$ from `p0` and 0.537
from `p20`; shuffles are near zero. Leave-one-band-out $R^2$ is 0.341 and 0.024. The
shared linear frequency probe therefore does not transfer to a held-out band, especially
at `p20`. This is a probe-level negative result, not proof that no transferable frequency
code exists.

All probe results are limited to the tested state, probe family, distribution, and
split. They do not establish model use or complete information preservation.

**Core conclusion.** `p20` ring distortion is strongly associated with forecast failure.
Even at failing bands, PCA capacity and held-out target decoding remain high. Ring
quality, decodability, and model use are separate claims.

## 3. Full-waveform residuals

`experiments/2_residual` decomposes each 32-sample residual with a per-window
least-squares projection onto the target-band basis. For each window,

```text
E_total = E_in + E_out
E_in    = E_gain + E_phase + E_aniso
```

Here $E_{\mathrm{gain}}=(g-1)^2$ and
$E_{\mathrm{phase}}=2g(1-\cos\psi)$. $E_{\mathrm{aniso}}$ is the signed in-band
residual after gain and phase; it can be negative. All energies are normalized by target
energy before aggregation.

Pass A covers 19 natural bands and 32 phases. Pass B covers nine bands, 20 advances, and
16 phases. Pass B reproduces Section 1 totals within $8.73\times10^{-8}$; the first 16
Pass A phases agree within $3.77\times10^{-8}$. The copy predictor is the last input
patch, passed through the same projector.

Failure composition is band-specific. At b5, total error is 2.07024: gain 0.40736,
phase 1.30852, and out-of-band 0.35436. At b7, total error is 0.67308: gain 0.43069,
phase 0.13773, and out-of-band 0.10466. Successful b5.3 has total error 0.00157,
including 0.00105 out of band and anisotropy $1.6\times10^{-5}$.

The b5 and b7 examples are illustrative. Across the ten natural failures, gain dominates
at b6, b7, b10, b11, b14, and b15; phase dominates at b5, b6.5, and b13; b9 is nearly
tied. A gain-dominated residual is the common case, not the only case.

Composition also changes with advance. At b8, phase energy is 0.00002 at natural
continuation and 2.57142 at $\Delta=0.9\pi$. Model total is below copy in 146/180
controlled cells. The natural geometry/capacity joins use 19 bands and the decoding
joins use nine. Spearman statistics are in `outputs/associations.json`; they are
descriptive only.

Out-of-band energy is the part a target-band phasor adjustment cannot reach. It is not a
bound on arbitrary hidden-state interventions. The decomposition does not identify a
repair, head causation, `R_b`, a Jacobian, or information sufficiency.

The archived `readout.py`, `rb_audit.py`, `gb_calibration.py`, and predictor files are
local reference only. They are not Section 3 evidence. Any future readout alignment needs
a fresh horizon-32 full-head Jacobian protocol.

**Core conclusion.** Failure has no single residual signature. Most failing bands are
gain-dominated, but phase can dominate and both components coexist with out-of-band
error. The decomposition describes the waveform error, not its hidden-state cause.

## 4. Scope and limitations

- The study uses pure tones and controlled per-patch rotations. It is not a benchmark
  claim.
- TimesFM 2.5 is the main model. The cross-model census is a 19-band behavioral
  replication.
- Probe claims are limited to the tested state, probe family, stimulus distribution, and
  split.
- A positive quadratic result would narrow a linear-probe null, not prove model use. The
  current quadratic probe is only a negative control.
- Residual decomposition and Spearman joins are descriptive. Out-of-band energy is not a
  bound on hidden-state interventions.
- Only `p0`, `p20`, and adjacent-token differences are probed. Intermediate-layer
  transport is not analyzed.
- Appendix toy, DFT, spectral, and aliasing results are consistency checks, not complete
  mechanisms. No circuit-level or training-data causal claim is made.

## 5. Conclusion

TimesFM 2.5 does not reliably implement the context-conditioned rotation family required
for elementary pure-tone continuation. The failures are not a simple frequency ordering,
and useful internal structure is not absent. At failing bands, `p20` rings are often
distorted, yet phase, advance, and target-phasor information remain decodable under
specific held-out protocols. The model still produces large gain, phase, and out-of-band
errors. Behavioral success on some bands therefore does not show general competence on
the function class, and decodability does not show that the model uses the information.

The contribution is a controlled failure analysis and a descriptive taxonomy, not a fix.
The causal computations, training conditions, and interventions behind the gap remain
open.

## 6. Figures and experiment map

| Slot | Evidence | Group | Artifact |
|---|---|---|---|
| Fig. 1 | Pure-tone census; dense advance map; canonical curves | `0_failure` | `census.png`, `advance_heatmap.png`, `advance_curves.png` |
| Fig. 2 | Tokenizer and last-block ring geometry | `1_representation` | `geometry.png` |
| Fig. 3 | `p0`/`p20` capacity; phase, advance, and target decoding | `1_representation` | `capacity.png`, `decoding.png` |
| Fig. 4 | Natural residual composition and descriptive joins | `2_residual` | `natural_residuals.png` |
| Appendix | Nine-band advance residual grid and copy reference | `2_residual` | `advance_residuals.png` |
| Appendix | Spectral, DFT, raw toy, and aliasing controls | `3_appendix` | maintained appendix artifacts |

Full-grid behavior, all 19 natural residual rows, and the complete nine-band advance grid
are appendix-ready. The main paper uses the canonical bands.

## 7. Reproduce

```bash
make -C experiments/0_failure
make -C experiments/1_representation
make -C experiments/2_residual
make -C experiments/3_appendix
uv run pytest -q
uv run ruff check .
uv run ty check
```

The repository has four maintained experiment groups. Shared harness code is in
`src/gap/`. `experiments/_archive/` is local reference material and is intentionally
untracked.
