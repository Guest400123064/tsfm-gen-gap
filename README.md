# Time Series Foundation Models Struggle on Circle Maps

### Frequency generalization gaps in time series foundation models

**Status**: 4-page workshop paper (AI4TS @ AAAI-27; 4 pages + optional appendix;
anonymous during review).

## Abstract

Pure-tone continuation is a minimal test of whether a time series foundation model can
infer a context-conditioned rotation family and apply it to the next patch. We evaluate
TimesFM 2.5 over 141 frequency bands and 20 controlled per-patch phase advances, with a
cross-model pure-tone census as a behavioral replication. Natural continuation is highly
band-dependent: only 59/141 bands jointly pass descriptive retention and phasor-error
cuts, while neither integer nor fractional bands form a uniformly failing or succeeding
class. We then analyze frozen tokenizer and last-block states. Phase-loop geometry and
held-out decoding show that useful predictive statistics remain accessible even at
failing bands, but positive probes do not establish that the model uses them. Finally,
an exact full-waveform decomposition separates target-band gain, phase, fractional-band
anisotropy, and out-of-band residuals. The dominant component differs across failures:
b5 is phase-dominant, whereas b7 is gain-dominant. Together, these results expose a
generalization gap not visible in aggregate benchmarks and provide a descriptive
anatomy of that gap, without claiming a causal circuit or a repair.

**TLDR**: TimesFM 2.5 fails on a structured subset of elementary pure-tone forecasts.
This repository separates that behavioral gap from descriptive ring geometry, held-out
linear/quadratic decodability, and exact full-waveform residual composition. A positive
probe shows decodability from a particular state and split, not that the model uses the
information; residual components do not identify a repair or causal mechanism.

## 1. Behavior

### 1.1 Function class and conventions

Let `x_j ∈ R^k`, `k=32`, be the `j`-th input patch:

```text
x_j(τ) = A cos(2π b τ/k + φ_j),    φ_j = φ_0 + jΔ.
```

The target is the next `h=32` samples. Its first phasor is `z_{T+1}=e^{iΔ}z_T`, where
`z_T` is the last input-patch phasor. `Δ` is the **total per-patch phase advance**.
Natural continuation is `Δ=2πb (mod 2π)`; `Δ=0` repeats the last input patch, including
for fractional `b`. A reported relative boundary jump is
`wrap(Δ-natural_delta(b))`, not `Δ` itself.

TimesFM 2.5 has input patch 32 and output patch 128. The evaluated 32-sample target is
the first quarter of its native output patch. The sufficient statistics for this target
are `(b, φ_T, Δ)`.

### 1.2 Frozen behavioral protocol

`experiments/0_failure` contains the cross-model pure-tone census and one dense TimesFM
2.5 sweep: context 512, horizon 32, 141 bands (`1.0,1.1,…,15.0`), 20 advances
(`0,0.1π,…,1.9π`), and 16 phases. Every one-decimal band's natural advance is on this
grid, so natural records are extracted rather than rerun. Each cell stores `r`, `Δk`,
complex mean `khat`, phase error/scatter, and normalized full-waveform MSE. The analytic
copy baseline has `r=1` and `Δk=|exp(iΔ)-1|`.

The canonical main-paper curves are `b=4,5,5.3,7,8,10.3`; complete heatmaps are appendix
material. The old assumption that off-grid bands generally work is not a claim gate:
claims below are rewritten from all 141 natural records.

### 1.3 Results

Across all 141 natural records, median `r=0.718`, median `Δk=0.227`, and median waveform
MSE is `0.0697`. Using descriptive cuts, 99/141 cells have `r≥0.5`, 59/141 have `r≥0.8`,
and 59/141 have `Δk≤0.2`; 59/141 jointly satisfy `r≥0.5` and `Δk≤0.2`. Among fractional
bands, 93/126 have `r≥0.5` and 55/126 have `r≥0.8`, versus 6/15 integer bands at `r≥0.5`.
Thus off-grid success is broad but incomplete, and integer-band failure is not universal.

| band | natural `Δ/π` | `r` | `Δk` | waveform MSE |
|---|---:|---:|---:|---:|
| 4 | 0 | 1.015 | 0.013 | 0.00039 |
| 5 | 0 | 0.135 | 1.309 | 2.06990 |
| 5.3 | 0.6 | 0.992 | 0.019 | 0.00157 |
| 7 | 0 | 0.124 | 0.751 | 0.67373 |
| 8 | 0 | 0.996 | 0.005 | 0.00007 |
| 10.3 | 0.6 | 0.943 | 0.105 | 0.01925 |

At fractional-band copy stimuli (`Δ=0`), median model `r=0.305` and `Δk=1.119`; the model
does not generically repeat the last patch. All results are scoped to this checkpoint and
stimulus distribution.

**Core conclusion.** TimesFM 2.5 does not reliably implement even this elementary
rotation family. The failure is structured but is not explained by an integer/fractional
or high-/low-frequency dichotomy.

## 2. Representation

`experiments/1_representation` is the single maintained Sec 2 group.

### 2.1 Ring geometry and capacity

Across 150 bands and 32 phases, tokenizer harmonic `R²` has median `0.996` and minimum
`0.972`; the last block has median `0.958` and minimum `-1.033`. The p0-vs-P20 capacity
contrast remains band-specific: for example, P20 PCA4 `R²` is `0.999` at b5 and `0.969`
at b7, while PCA2 is `0.962` and `0.702`. Geometry and probe capacity are descriptive;
neither implies that the forecast head uses the code.

### 2.2 Frozen decoding protocol

The decoding grid uses bands `4,5,5.3,6,7,8,10,10.3,15`, the same 20 advances and 16
phases as Sec 1, and the deployed per-patch revin path.

- Last-input-patch phase: linear and quadratic probes, leave-one-phase-out within band.
- Advance `[cosΔ,sinΔ]`: both probes, leave-one-`Δ`-out; compare p0/P20 last tokens with
  `h_t-h_{t-1}`.
- True next-window phasor: direct linear and quadratic probes, leave-one-`Δ`-out.
- Frequency: shared across-band PCA-16 linear probes with held-out phases, plus a
  separate leave-one-band-out generalization result.

On this fixed 20-point grid, leave-one-`Δ`-out tests dense/local `Δ` interpolation:
neighboring advances remain in training. It does not test sparse-grid or out-of-range
advance extrapolation.

The nonlinear readout is only degree-2 features after train-fold PCA (maximum rank 16).
PCA, scaling, and ridge are fit on training folds. Alpha selection uses grouped inner CV
matching the outer phase/advance/band unit. Every family has a training-fold mean and a
fixed-seed target-shuffle control. Amplitude is fixed; no amplitude-decoding claim is
made.

### 2.3 Results and claim gates

P20 linear last-patch phase `R²` is `0.995–1.000` across the nine bands; linear advance
`R²` is `0.517–0.911`, and direct linear target-phasor `R²` is `0.602–0.953`. The old
b5/b5.3 linear-target-null result did not replicate under this dense grid with grouped
CV; it is not directly comparable to the old sparse six-`Δ` result. PCA-16 quadratic
probing is not uniformly better: target `R²` is negative at b5/b6/b7/b15
(`-1.650/-3.759/-0.809/-6.461`). Token differences do not consistently improve advance
decoding.

Frequency held-out-phase `R²` is `0.615` from p0 and `0.537` from P20, with near-zero
shuffle scores. Leave-one-band-out generalization is `0.341` and `0.024`, respectively;
this separate split does not erase shared held-out-phase decodability. All results are
limited to the tested state, probe, distribution, and split. They do not establish model
use or complete information preservation.

**Core conclusion.** Failing forecasts can coexist with well-ordered ring geometry and
strong held-out decodability. Representation quality alone therefore does not explain
forecast success, and probe accuracy is not evidence of model use.

## 3. Full-waveform residuals

`experiments/2_residual` exactly decomposes each 32-sample residual into target-band gain,
phase, explicit fractional-band anisotropy, and orthogonal out-of-band energy. Pass A
covers 19 natural bands × 32 phases; Pass B covers nine bands × 20 advances × 16 phases
and computes the last-patch copy predictor through the same least-squares projector.
Per-window energies are normalized by target energy before aggregation. All 180 Pass B
totals reproduce Sec 1 within `8.73e-8`; Pass A first-16 subsets agree within `3.77e-8`.

Failure composition is band-specific. At b5, total normalized error is 2.07024, comprising
0.40736 gain, 1.30852 phase, and 0.35436 out-of-band energy. At b7, total 0.67308 comprises
0.43069 gain, 0.13773 phase, and 0.10466 out of band. Thus b5 is phase-dominant and b7 is
gain-dominant; neither signature is universal. Successful b5.3 has total 0.00157, including
0.00105 out of band and explicit anisotropy `1.6e-5`. P20 PCA4 target `R²` remains 0.999 at
b5 and 0.969 at b7, so high decodability coexists with large waveform error.

Residual composition also varies with advance: b8 phase energy is 0.00002 at natural
continuation but 2.57142 at `Δ=0.9π`. Model total is below copy in 146/180 controlled
cells. Natural geometry/capacity joins use 19 bands and decoding joins use nine; Spearman
statistics are reported separately in `outputs/associations.json` and are descriptive only.
Out-of-band residual is the component unreachable by changing only the target-band phasor,
not a bound on arbitrary hidden-state interventions. No repair, head-causation, `G_b`,
`R_b`, Jacobian, or information-sufficiency claim is made.

**Core conclusion.** Forecast failure has no single residual signature: phase error
dominates b5, gain error dominates b7, and out-of-band energy remains in both. These
components describe what is wrong with the waveform, not which hidden-state component
caused it or how to repair it.

The previous `readout.py`, `rb_audit.py`, `gb_calibration.py`, inconclusive predictor,
and their outputs remain local under `experiments/_archive/`; they are not Sec 3 evidence.
Any future readout alignment requires a fresh horizon-32 full-head Jacobian protocol.

## 4. Scope and limitations

- Pure tones and controlled per-patch rotations only; this is not a benchmark claim.
- TimesFM 2.5 is the main model; the cross-model census is a behavioral replication.
- Probe claims are limited to the state, probe family, stimulus distribution, and split.
- Quadratic recovery would narrow a linear-probe null, not prove model use.
- Residual decomposition and Spearman joins are descriptive; out-of-band energy is not a
  bound on hidden-state interventions and no component implies a repair or causal site.
- Only p0/P20 and adjacent-token differences are probed; intermediate-layer transport is
  not analyzed.
- Appendix toy, DFT, spectral, and aliasing results are consistency checks, not complete
  mechanisms. No circuit-level or data-side causal claim is made.

## 5. Conclusion

TimesFM 2.5 does not reliably learn the context-conditioned rotation family required for
elementary pure-tone continuation. Its failures are neither a simple frequency ordering
nor a wholesale absence of useful internal structure: phase, advance, and target-phasor
information remain decodable under specific held-out protocols, including at failing
bands. Yet the deployed forecasts retain substantial and heterogeneous gain, phase, and
out-of-band errors. Behavioral success on some bands therefore does not establish general
competence on the function class, and representation decodability does not establish that
the model has learned to use that representation.

The contribution is a controlled failure analysis and a descriptive taxonomy, not a fix.
Identifying the causal computations, training conditions, and interventions responsible
for the gap remains future work.

## 6. Figures and experiment map

| Slot | Evidence | Group | Artifact |
|---|---|---|---|
| Fig. 1 | Pure-tone census; dense advance map; canonical curves | `0_failure` | `census.png`, `advance_heatmap.png`, `advance_curves.png` |
| Fig. 2 | Tokenizer/last-block ring geometry | `1_representation` | `geometry.png` |
| Fig. 3 | p0/P20 capacity; phase/Δ/target decoding | `1_representation` | `capacity.png`, `decoding.png` |
| Fig. 4 | Natural residual composition and descriptive geometry joins | `2_residual` | `natural_residuals.png` |
| Appendix | Nine-band advance residual grid and copy reference | `2_residual` | `advance_residuals.png` |
| Appendix | Spectral, DFT, raw toy, aliasing controls | `3_appendix` | maintained appendix artifacts |

Full-grid behavior, all 19 natural residual rows, and the complete nine-band advance grid
are appendix-ready. The main paper emphasizes the canonical bands.

## 7. Reproduce

```bash
make -C experiments/0_failure
make -C experiments/1_representation
make -C experiments/2_residual
uv run pytest -q
uv run ruff check .
uv run ty check
```

The repository has four maintained experiment groups: `0_failure`, `1_representation`,
`2_residual`, and `3_appendix`. Shared harness code is in `src/gap/`.
`experiments/_archive/` is local reference material and is intentionally untracked.
