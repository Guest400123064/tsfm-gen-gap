# PLAN — behavior, representation, and residuals

**Status**: Section 1 behavior, Section 2 representation, and Section 3 full-waveform
residuals are implemented. Documentation claims are aligned with the current artifacts.
One artifact refresh remains open: the Group 1 figures are older than the final plotting
and probe code. Readout, intervention, and causal analyses remain deferred.

## 0. Object and claim boundary

For 32-sample input patches,

```text
x_j(τ) = A cos(2πbτ/32 + φ + jΔ).
```

`Δ` is total per-patch advance, in radians. Natural continuation is
`Δ=2πb (mod 2π)`; `Δ=0` is a repeated-patch copy stimulus, including for fractional `b`.
The target is the next 32 samples, the first quarter of TimesFM 2.5's native 128-sample
output patch.

The paper asks three questions:

1. Does TimesFM implement the tested context-conditioned rotation family?
2. What phase, frequency, advance, and target information is decodable from `p0` and
   `p20`?
3. What does the complete waveform residual contain?

Geometry, probes, residual components, and their joins are descriptive. A positive
held-out probe supports decodability from that state, probe family, distribution, and
split. It does not show model use. A linear null followed by quadratic recovery would
only show a limitation of the linear probe.

Casing is fixed: `p0` and `p20` are lowercase; scalars are italic; vectors are bold
italic lowercase; matrices are bold uppercase.

## 1. Section 1 — behavior

### Protocol

- Model `google/timesfm-2.5-200m-pytorch`, context 512, horizon 32, seed 0.
- Bands `1.0,1.1,…,15.0` (141), advances `0,0.1π,…,1.9π` (20), phases 16.
- Natural records are extracted from their grid cells. There is no duplicate natural
  sweep.
- Copy-last-patch is analytic: `r=1`, `Δk=|exp(iΔ)-1|`.
- Each cell stores phase count, mean/std `r` and `Δk`, complex mean `khat`, mean
  absolute phase error, phase scatter, and normalized full-waveform MSE.
- Canonical main curves: b4, b5, b5.3, b7, b8, b10.3. Full heatmaps are appendix
  figures.
- The cross-model census covers 19 bands. It is a behavioral replication, not a
  universality claim.

### Evidence

The 2,820-cell artifact passes grid, finiteness, phase-count, and natural/copy-label
validation. At natural advance, median `r=0.718`, median `Δk=0.227`, and median waveform
MSE is `0.0697`. Using these descriptive cuts:

- 99/141 cells have `r≥0.5`.
- 59/141 have `r≥0.8`.
- 59/141 have `Δk≤0.2`.
- 59/141 pass both `r≥0.5` and `Δk≤0.2`.

The joint count is threshold-dependent: 36/59/87 cells pass `r≥0.5` with
`Δk≤0.1/0.2/0.3`. At `r≥0.8` and `Δk≤0.2`, 52/141 pass.

Fractional bands pass `r≥0.5` in 93/126 cases; integer bands pass in 6/15 (Fisher exact
`p=0.014`). Band index correlates with `r` (Spearman `ρ=-0.546`) and `Δk`
(`ρ=+0.568`). Frequency and integer status are therefore associated with failure, but
neither determines it. Canonical b5 vs b5.3 and b7 vs b8 are clear exceptions.

Canonical behavior: b4/b8/b5.3 have `r=1.015/0.996/0.992` and
`Δk=0.013/0.005/0.019`; b5/b7 have `r=0.135/0.124` and `Δk=1.309/0.751`.
Fractional-band copy stimuli have median `r=0.305` and `Δk=1.119`.

Artifacts: `outputs/{census,advance}.json`;
`figs/{census,advance_heatmap,advance_curves}.png`.

## 2. Section 2 — representation

### Protocol

`experiments/1_representation` contains:

- `geometry.py`: 150-band × 32-phase harmonic ring protocol.
- `capacity.py`: `p0` vs `p20` landmark and fold-safe PCA2/PCA4 capacity.
- `decoding.py`: bands 4, 5, 5.3, 6, 7, 8, 10, 10.3, 15; 20 advances; 16 phases;
  deployed running-stat revin path.
- `plot.py`: `geometry.png`, `capacity.png`, `decoding.png`.

| Target | States | Probe and split |
|---|---|---|
| Last-patch phase | `p0`, `p20` last token | linear + quadratic; leave-one-phase-out within band |
| Advance `[cosΔ,sinΔ]` | `p0`/`p20` last and `h_t-h_{t-1}` | linear + quadratic; leave-one-`Δ`-out within band |
| True next-window phasor | `p0`, `p20` last token | direct linear + quadratic; leave-one-`Δ`-out within band |
| Frequency | `p0`, `p20` last token | shared PCA-16 linear; held-out phases and leave-one-band-out |

The fixed 20-point leave-one-`Δ`-out protocol tests dense/local interpolation. Neighboring
advances remain in training. It does not test sparse-grid or out-of-range extrapolation.

Quadratic means degree-2 features after train-fold PCA with maximum rank 16. PCA,
scaling, and ridge are fit on training folds. Outer leave-one-`Δ`-out folds use grouped
inner alpha CV. PCA and scaling are fit once on the outer training fold, not refit inside
each inner fold. Every family has a mean and one fixed-seed target shuffle.

### Evidence

Tokenizer `p0` harmonic ring `R²` has median 0.996 and minimum 0.972. The last block has
median 0.958 and minimum `-1.033`.

`p20` ring fits are strongly associated with failure. Harmonic `R²` is 0.426 at b5,
0.205 at b6, 0.252 at b7, and `-1.033` at b15. Working bands are 0.992 at b4, 0.995 at
b8, and 0.981 at b5.3. Across 19 natural bands, ring `R²` and retention have Spearman
`ρ=0.912`.

Capacity diverges from ring quality. `p20` PCA4 target `R²` is 0.999 at b5 and 0.969 at
b7; PCA2 is 0.962 and 0.702. High capacity can coexist with a distorted ring.

`p20` linear phase decoding is `0.995–1.000`; linear advance is `0.517–0.911`; direct
linear target decoding is `0.602–0.953`. The old b5/b5.3 linear-target-null result did
not replicate under this dense grid and is not comparable to the old sparse six-`Δ`
result.

The quadratic probe is worse at all nine bands. Target scores are negative at
b5/b6/b7/b15 (`-1.650/-3.759/-0.809/-6.461`); the largest shuffle magnitude is
`-0.4145`. It is a negative control. It does not test whether nonlinear information is
absent.

Linear token differences never improve advance decoding. Quadratic differences are
positive at 8/9 bands and beat `p20` quadratic at 5/9. The `p0` difference reaches
`0.999` at b5.3 and b10.3. This is band-specific nonlinear decodability, not a
consistent improvement and not a claim about model use.

Frequency held-out-phase `R²` is 0.615 (`p0`) and 0.537 (`p20`). Leave-one-band-out is
0.341 and 0.024. The shared linear probe does not transfer to a held-out band, especially
at `p20`. This is a probe-level negative result, not proof that no transferable frequency
code exists.

### Outcome-dependent writing rules

1. Report all nine bands and both frequency splits with controls.
2. Do not infer model use from geometry, capacity, or decodability.
3. Do not call quadratic probing a nonlinear-recovery test.
4. State the negative leave-one-band-out result directly.
5. No `R_b`, local-Jacobian, residual-causality, repair, or calibration claim.

## 3. Section 3 — full-waveform residuals

### Protocol and validation

`experiments/2_residual` uses one TimesFM load for both passes. Pass A has 19 natural
bands and 32 phases, ordered as Section 1's 16 full-circle phases followed by their
interleaved midpoints. Pass B has nine bands, 20 advances, and 16 phases. Both use
context/horizon 512/32 and the deployed forecast path.

Every window uses the shared least-squares band basis, target-energy normalization, and
per-window decomposition before aggregation. Wrapped phase uses circular aggregates.
Copy is the last input patch and uses the same projector.

The exact identities are:

```text
E_total = E_in + E_out
E_in    = E_gain + E_phase + E_aniso
```

`E_gain` and `E_phase` are non-negative. `E_aniso` is a signed residual after gain and
phase, not an energy. Integer-band anisotropy is numerical zero. In the advance pass it
ranges from `-0.00326` to `0.00935`.

Pass B matches Section 1 within `8.73e-8`; Pass A first-16 subsets match within
`3.77e-8`. The artifact has 19 natural and 180 advance records, all finite, with no raw
predictions.

### Evidence

Natural b5 has total/gain/phase/out energies `2.07024/0.40736/1.30852/0.35436`; b7 has
`0.67308/0.43069/0.13773/0.10466`. Successful b5.3 has total `0.00157`, out `0.00105`,
and anisotropy residual `1.6e-5`; b10.3 has total `0.01921` and residual `3.8e-5`.

Among the ten natural failures (`r<0.5`):

- Gain-dominated: b6, b7, b10, b11, b14, b15.
- Phase-dominated: b5, b6.5, b13.
- Nearly tied: b9.

Most failures are gain-dominated. b5 and b7 are illustrative examples, not a balanced
split.

Across advances, b8 phase energy ranges from `0.00002` naturally to `2.57142` at `0.9π`.
Model total is below copy in 146/180 cells. Copy has `g=1`, zero out-of-band energy, and
maximum fractional anisotropy magnitude `0.00119`.

Spearman joins are separated into 19-band natural and 9-band decoding samples in
`outputs/associations.json`. They are descriptive, not causal.

Out-of-band energy only means unreachable by changing the target-band phasor. It is not
an intervention bound. No `G_b`, hidden-state intervention, `R_b`, Jacobian, readout,
repair, calibration, or causal claim is part of Section 3. Archived readout and
predictor artifacts stay local and are not evidence.

## 4. Validation and release checklist

- `phase_advance_contexts` honors horizons beyond 32; natural fractional generators match
  `pure_tone_contexts`; integer wraparound labels natural `Δ=0` correctly.
- Synthetic quadratic probe recovers `cos(φ+Δ),sin(φ+Δ)` while matched linear cannot.
  Outer and inner folds are disjoint; PCA excludes test rows.
- Section 1 JSON: 2,820 finite cells, 16 phases each, natural labels at expected
  columns, no raw predictions.
- Section 2 JSON: all preregistered bands, states, splits, controls, and families; no
  NaN/Inf.
- Section 3 JSON: 19 natural and 180 advance cells; finite values; analytic copy checks;
  no raw predictions; Section 1 consistency gates pass at `1e-5`.
- Run all four default Makefiles end to end.
- Inspect every generated PNG for labels, natural markers, residual components, copy
  references, legibility, and JSON agreement.
- Run `pytest -q`, `ruff check .`, `ty check`, and the ponytail self-review.
- Keep `experiments/_archive/` untracked.

## 5. Open items

1. Regenerate the Group 1 JSON with the current `probe.py`. The figures have been redrawn
   after the label and annotation fixes, but the JSON still predates the probe refactor.
   Check the b5.3 annotation after the full rerun.
2. Decide whether to keep token-difference results in the main figure or move them to
   the appendix.
3. Write the 4-page paper draft from the corrected claims.
4. Causal steering and hidden-state interventions remain appendix/future work. They are
   not part of the current evidence chain.
