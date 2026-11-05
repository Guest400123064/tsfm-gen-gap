# PLAN — behavior and representation

**Status**: Sec 1 dense behavior and Sec 2 consolidated geometry/probing are complete and
validated end to end. Sec 3 residual/readout analysis is deferred. This document uses
actual maintained artifacts only; archived numbers are not carried forward as new claims.

## 0. Object and claim boundary

For 32-sample input patches,

```text
x_j(τ) = A cos(2πbτ/32 + φ + jΔ).
```

`Δ` is total per-patch advance. Natural continuation is `Δ=2πb (mod 2π)`; `Δ=0` is a
repeated-patch/copy stimulus even for fractional `b`. The target is the next 32 samples,
the first quarter of TimesFM 2.5's native 128-sample output patch.

The paper asks (1) whether TimesFM learns the tested context-conditioned rotation family
and (2) what phase/frequency/advance/target information is decodable from p0 and P20.
Geometry and probes are descriptive. A positive held-out probe licenses decodability only
from that state, probe family, distribution, and split—not model use. A linear null with
quadratic recovery licenses only a nonlinear-binding limitation of the linear probe.

## 1. Sec 1 — behavior

### Frozen protocol

- Model `google/timesfm-2.5-200m-pytorch`, context 512, horizon 32, seed 0.
- Bands `1.0,1.1,…,15.0` (141), advances `0,0.1π,…,1.9π` (20), phases 16.
- Natural records are extracted from their grid cells. No duplicate natural sweep.
- Copy-last-patch is analytic: `r=1`, `Δk=|exp(iΔ)-1|`.
- Each cell stores phase count, mean/std `r` and `Δk`, complex mean `khat`, mean absolute
  phase error, phase scatter, and normalized full-waveform MSE.
- Canonical main curves: `b=4,5,5.3,7,8,10.3`; complete heatmaps are appendix figures.
- Cross-model `census.py` remains a behavioral replication, not a universality claim.

### Evidence status

The complete 2,820-cell artifact has regenerated and passed grid, finiteness, phase-count,
and natural/copy-label validation. At natural advance, median `r=0.718`, `Δk=0.227`, and
median waveform MSE is `0.0697`; 99/141 cells have `r≥0.5`, 59/141 have `r≥0.8`, and 59/141 have
`Δk≤0.2`. Fractional bands have `r≥0.5` in 93/126 cases and `r≥0.8` in 55/126; 6/15
integer bands have `r≥0.5`. Off-grid success is therefore incomplete and integer failure
is not universal. Canonical b4/b8/b5.3 have `r=1.015/0.996/0.992` and
`Δk=0.013/0.005/0.019`; b5/b7 have `r=0.135/0.124` and `Δk=1.309/0.751`.
Fractional-band copy stimuli have median model `r=0.305` and `Δk=1.119`.

Artifacts: `outputs/{census,advance}.json`; `figs/{census,advance_heatmap,advance_curves}.png`.
All three figures have been inspected, including natural markers, numeric axes, unclipped
scales, and the canonical-curve legend.

## 2. Sec 2 — representation

### Maintained group

`experiments/1_representation` consolidates the old anatomy/probing groups:

- `geometry.py`: unchanged 150-band × 32-phase harmonic ring protocol.
- `capacity.py`: unchanged p0-vs-P20 landmark and fold-safe PCA2/PCA4 protocol.
- `decoding.py`: nine bands `4,5,5.3,6,7,8,10,10.3,15`, 20 advances, 16 phases, revin path.
- `plot.py`: `geometry.png`, `capacity.png`, `decoding.png`, using shared AAAI style.

### Frozen decoding protocol

| Target | States | Probe/split |
|---|---|---|
| Last-input-patch phase | p0, P20 last token | linear + quadratic; leave-one-phase-out within band |
| Advance `[cosΔ,sinΔ]` | p0/P20 last and `h_t-h_{t-1}` | linear + quadratic; leave-one-`Δ`-out within band |
| True next-window phasor | p0, P20 last token | direct linear + quadratic; leave-one-`Δ`-out within band |
| Frequency | p0, P20 last token | shared PCA-16 linear; held-out phases and separate leave-one-band-out |

The fixed 20-point leave-one-`Δ`-out protocol tests dense/local `Δ` interpolation, with
neighboring advances retained in training—not sparse-grid or out-of-range extrapolation.

Quadratic means degree-2 features after train-fold PCA with maximum rank 16. PCA, scaling,
and ridge are training-fold-only. Outer leave-one-`Δ`-out folds use grouped inner alpha CV,
never row-wise LOO over the same advance. Every family has mean and one fixed-seed target
shuffle. Amplitude is fixed; no amplitude-decoding claim.

### Outcome-dependent writing rules

1. Report all nine bands and both frequency splits with controls.
2. A linear null followed by quadratic recovery is a linear-probe limitation only.
3. If phase and `Δ` decode but the direct target does not, say binding/rotation is not
   recovered by the tested probes; do not claim complete information preservation.
4. Do not infer use from geometry, capacity, or decodability.
5. No `R_b`, local-Jacobian, residual-causality, repair, or calibration claim in Sec 2.

### Evidence status

Geometry, capacity, and decoding have regenerated end to end. Geometry summaries are
tokenizer harmonic `R²` median `0.996`, minimum `0.972`; P20 median `0.958`, minimum
`-1.033`. Capacity varies by band and is not a forecast-use metric.

P20 linear phase `R²` is `0.995–1.000`, advance `0.517–0.911`, and direct target
`0.602–0.953` across all nine bands. The old b5/b5.3 linear-target-null result did not
replicate under the new dense grid with grouped CV and is not directly comparable to the
old sparse six-`Δ` result. Quadratic target scores are negative at b5/b6/b7/b15
(`-1.650/-3.759/-0.809/-6.461`), so there is no linear-null/nonlinear-recovery claim.
Token differences do not consistently improve advance decoding. Frequency
held-out-phase `R²` is `0.615` (p0) and `0.537` (P20); leave-one-band-out is `0.341`
and `0.024`, with near-zero shuffles. All claims remain decodability-only.

## 3. Deferred Sec 3 — residual/readout analysis

The old `readout.py`, untracked `rb_audit.py`/`gb_calibration.py` and their outputs, and
the inconclusive predictor are preserved intact in
`experiments/_archive/sec2_pre_consolidation/`. They are excluded from maintained
Makefiles and Ruff, not deleted.

Next-stage questions retained from the audit:

- Recompute readout alignment at horizon 32 using the full-head Jacobian, including the
  SiLU branch. The archived `R_b` uses a 128-step residual branch and cannot support a
  maintained alignment claim.
- Decide whether a layer/token transport analysis is needed; otherwise keep the
  analyzer → transport → readout taxonomy explicitly descriptive.
- Separate distortion/alignment correlations from causal evidence; b4 is a counterexample
  to any simple sufficiency claim for residual-plane alignment.
- Any residual, causal intervention, repair, calibration, or probe-based predictor needs a
  fresh protocol. The archived predictor has `r=1` by construction and is inconclusive.
- MLP/RFF probes, circuit analysis, new toy models, and new dependencies are out of the
  current pass.

## 4. Validation and release checklist

- `phase_advance_contexts` honors horizons beyond 32; natural fractional generators match
  `pure_tone_contexts`; integer wraparound labels natural `Δ=0` correctly.
- Synthetic quadratic probe recovers `cos(φ+Δ),sin(φ+Δ)` while matched linear cannot;
  outer/inner folds are disjoint and PCA excludes test rows.
- Sec 1 JSON: exactly 2,820 finite cells, 16 phases each, natural labels at expected
  columns, no raw predictions.
- Sec 2 JSON: all preregistered bands, states, splits, controls, and families; no NaN/Inf.
- Run both default Makefiles end to end; open every generated PNG and inspect labels,
  natural markers, legibility, and agreement with JSON.
- Run `pytest -q`, `ruff check .`, `ty check`, and ponytail self-review.
- Review `git status --short`; archive stays untracked/local. No commit or push.
