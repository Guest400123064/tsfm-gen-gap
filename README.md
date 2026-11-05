# Time Series Foundation Models Struggle on Circle Maps

### Frequency generalization gaps in time series foundation models

**Status**: 4-page workshop paper (AI4TS @ AAAI-27; 4 pages + optional appendix;
anonymous during review).

**TLDR**: TimesFM 2.5 fails on a structured subset of elementary pure-tone forecasts.
This repository separates that behavioral gap from descriptive ring geometry and
held-out linear/quadratic decodability. A positive probe shows decodability from a
particular state and split, not that the model uses the information.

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

## 3. Next stage: residual and readout analysis

The previous `readout.py`, `rb_audit.py`, `gb_calibration.py`, inconclusive predictor,
and their outputs are preserved under the local, untracked `experiments/_archive/`.
They are not Sec 2 evidence and do not run in either maintained default Makefile.

The next stage must recompute any readout alignment at horizon 32 with the full head
Jacobian, including the SiLU branch; the archived `R_b` uses the 128-step residual
branch only. Transport, layer/token coverage, residual causality, and any repair or
calibration remain open. The analyzer → transport → readout taxonomy is descriptive,
not a measured causal account.

## 4. Scope and limitations

- Pure tones and controlled per-patch rotations only; this is not a benchmark claim.
- TimesFM 2.5 is the main model; the cross-model census is a behavioral replication.
- Probe claims are limited to the state, probe family, stimulus distribution, and split.
- Quadratic recovery would narrow a linear-probe null, not prove model use.
- Only p0/P20 and adjacent-token differences are probed; intermediate-layer transport is
  not analyzed.
- Appendix toy, DFT, spectral, and aliasing results are consistency checks, not complete
  mechanisms. No circuit-level or data-side causal claim is made.

## 5. Figures and experiment map

| Slot | Evidence | Group | Artifact |
|---|---|---|---|
| Fig. 1 | Pure-tone census; dense advance map; canonical curves | `0_failure` | `census.png`, `advance_heatmap.png`, `advance_curves.png` |
| Fig. 2 | Tokenizer/last-block ring geometry | `1_representation` | `geometry.png` |
| Fig. 3 | p0/P20 capacity; phase/Δ/target decoding | `1_representation` | `capacity.png`, `decoding.png` |
| Appendix | Spectral, DFT, raw toy, aliasing controls | `3_appendix` | maintained appendix artifacts |

Full-grid behavior and the complete nine-band decoding table are appendix-ready. The
main paper emphasizes the canonical bands.

## 6. Reproduce

```bash
make -C experiments/0_failure
make -C experiments/1_representation
uv run pytest -q
uv run ruff check .
uv run ty check
```

The repository has three maintained experiment groups: `0_failure`, `1_representation`,
and `3_appendix`. Shared harness code is in `src/gap/`. `experiments/_archive/` is local
reference material and is intentionally untracked.
