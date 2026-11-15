# Group 1 — full-waveform residuals

## TLDR

Natural failures have different residual signatures. Most are gain-dominated
(b6/b7/b10/b11/b14/b15), while b5/b6.5/b13 are phase-dominated and b9 is nearly tied.
High `p20` target decodability coexists with large waveform error. These decompositions
describe the error; they do not show a repair or a causal site.

## Paper order and build dependency

The paper order is **§1 failure → §2 residual (this group) → §3 representation**. The
build order is the reverse: this group consumes frozen artifacts from the representation
group.

| role | artifact |
|---|---|
| behavior cells for consistency checks | `../0_failure/outputs/advance.json` |
| `p20` geometry/capacity joins | `../2_representation/outputs/capacity.json` |
| `p20` phase/advance/target decoding joins | `../2_representation/outputs/decoding.json` |

The directory numbers (`0_failure`, `1_residual`, `2_representation`) follow the paper,
not the build. Generate `2_representation` first even though it is §3, then this group.
The rename from `2_residual` changes paths only; no band, advance, phase, model, split,
seed, normalization, or tolerance in the numerical protocol changed.

This group recomputes only full-waveform forecasts. It loads no hidden states and reruns
no probe.

## What it does

### Stimuli and axes

All stimuli use 32 samples per patch, context 512 (16 patches), horizon 32 (one patch),
amplitude `sqrt(2)`, and the fixed-seed TimesFM 2.5 200M checkpoint. A patch is

```text
x_j(tau) = sqrt(2) cos(2*pi*b*tau/32 + phi_0 + j*Delta),  tau = 0..31.
```

- **Band `b`** is cycles per 32-sample patch. Pass A uses 19 natural bands
  `1, 2, 3, 4, 4.5, 5, 5.3, 6, 6.5, 7, 8, 9, 10, 10.3, 11, 12, 13, 14, 15`
  (15 integers plus four fractional bands). Pass B uses
  `4, 5, 5.3, 6, 7, 8, 10, 10.3, 15`, chosen to span working and failing cells.
- **Advance `Delta`** is the total phase advance from one input patch to the next.
  Pass B uses the fixed grid `Delta = k*pi/10`, `k = 0..19` (`0` to `1.9*pi`).
  Natural continuation is `Delta = 2*pi*b mod 2*pi`; `Delta = 0` repeats the last patch.
- **Phase `phi_0`** is the patch-zero phase. Pass A uses 32 phases: the 16 full-circle
  values `2*pi*j/16` first, then their interleaved midpoints `+pi/16`, which together
  form the 32-point grid. Pass B uses the first 16 values.

### Pass A — natural bands

`pure_tone_contexts` builds 19 bands × 32 phases = 608 windows. Each window is a
continuous tone, and the target is the next 32 samples. For an integer band the natural
advance is zero and the target equals the last input patch; for a fractional band the
target is a genuinely advanced continuation. The first 16 phases per band are exactly
the §1 behavior grid, which makes the consistency check below possible.

### Pass B — controlled advances

`phase_advance_contexts` builds 9 bands × 20 advances × 16 phases = 2,880 windows.
Input patch `j` carries phase `phi_0 + j*Delta`, and the target is the next patch,
`phi_0 + 16*Delta`. The target is therefore *not* always a copy:

- at `Delta = 0` the target is the last input patch for every band (copy);
- at `Delta = natural_delta(b)` the target is natural continuation;
- at every other `Delta` the target is a nonnatural rotation.

Integer bands are the important case. There `natural_delta(b) = 0`, so natural
continuation and copy coincide; success on integers alone cannot distinguish
rotation from lookup/copy. The nineteen nonnatural advances per integer band supply
that contrast. At fractional bands the natural advance is nonzero, so natural
continuation is already a rotation.

### Per-window projection and target-energy normalization

Every forecast `y_hat` and target `y` is 32 samples. For band `b`, both are projected
onto the exact least-squares cosine/sine basis

```text
P_b = argmin_c ||x - [cos(2*pi*b*t/32), sin(2*pi*b*t/32)] c||^2.
```

The complex coefficient is `z(x) = c_cos - i*c_sin`. This is a least-squares
projection, never a DFT bin: for any band, including fractional `b`, the two basis
columns span both phases of a pure tone at `b`.

Errors are normalized per window by the target energy `||y||^2`:

```text
E_total = ||y_hat - y||^2 / ||y||^2
E_in    = ||P_b (y_hat - y)||^2 / ||y||^2
E_out   = E_total - E_in
khat    = z(y_hat) / z(y),   g = |khat|,   psi = wrapped angle(khat)
E_gain  = (g - 1)^2
E_phase = 2 g (1 - cos psi)
```

The target-energy normalization removes amplitude-scale differences across windows;
the target energy is always positive, and the ratio is undefined only if `z(y) = 0`
(not possible for these full-period tones).

### Aggregation order

Aggregation is per window, then per cell, then across bands:

1. Decompose each of the 32 (Pass A) or 16 (Pass B) phase windows independently.
2. Average `E_total`, `E_in`, `E_out`, `E_gain`, `E_phase`, `E_aniso`, `r`, and `dk`
   over phases (mean and population std). Average complex `khat` by real/imaginary
   parts.
3. Aggregate `psi` circularly: mean direction `angle(mean(exp(i*psi)))` and circular
   population std `sqrt(-2*log(R))`, with resultant length `R` clipped at 1.
4. Use the per-cell means for tables and Spearman joins. No window-level pooling across
   bands or advances occurs before step 2.

### Copy predictor

The copy predictor is the last input patch, `x[-32:]`, passed through the same
`decompose` function at the target band. It requires no model inference. At `Delta = 0`
it is the exact target. Copy has `g = 1` and zero out-of-band energy by construction
(observed maximum `|g-1| = 1.4e-8`, maximum `E_out = 4.6e-15`); for fractional bands a
small signed anisotropy remains (maximum `|E_aniso| = 0.00119`) because the 32-sample
cosine/sine basis is not orthogonal there. The two copy curves in the advance figure
nearly overlap for that reason.

### Decomposition identity and anisotropy

```text
E_total = E_in + E_out
E_in    = E_gain + E_phase + E_aniso
```

`E_gain` and `E_phase` are the polar contributions of the complex ratio. `E_aniso` is
the **signed in-band remainder** after removing those terms; it is not an energy and can
be negative. For integer bands the basis is orthogonal and the identity closes to
numerical precision (values near `1e-16`). For fractional bands a small signed remainder
appears, which is why the figure annotates it separately instead of stacking it as a
magnitude. No anisotropy value is treated as an error budget or as evidence of a
particular mechanism.

### Consistency with §1 behavior

Two checks tie the new decomposition to the frozen behavior artifact:

- Pass B: every `(band, Delta)` cell summary is compared with the matching
  `advance.json` cell on `waveform_mse_mean/std`, `r_mean`, and `dk_mean`.
- Pass A: the first 16 phases of each natural band are compared with the §1 natural
  cell at `Delta = natural_delta(b)` on the same four quantities.

The tolerance is `1e-5`; observed maxima are `8.73e-8` (180 Pass B cells) and `3.77e-8`
(19 Pass A bands). The script raises `RuntimeError` if either check fails. These checks
validate data generation and aggregation equivalence with §1; they do not add new model
evidence.

### Descriptive joins

Joins attach frozen representation measurements to band-level residual summaries:

- Natural records (`n = 19`): `p20` harmonic ring `R^2`, landmark `R^2`, fold-safe PCA2
  and PCA4 target `R^2`, and the capacity-model median retention.
- Advance bands (`n = 9`): `p20` phase, advance (`Delta`), and true-target decoding `R^2`
  from both linear and quadratic probes.
- `associations.json` reports Spearman `rho` for each predictor/outcome pair. The natural
  set has 4 capacity predictors × 7 outcomes (28 rows); the decoding set has 4 predictors
  (`Delta`/target × linear/quadratic) × 5 residual outcomes (20 rows).

These joins are **descriptive only**. Bands are not independent samples, `n = 19` or `9`
is small, the predictors are themselves estimated from the same checkpoint, and no
multiple-comparison correction or causal identification is applied. A positive `rho`
means that bands with higher representation scores tend to have smaller residuals; it
does not mean the representation causes or prevents the error. Exact values are in
`outputs/associations.json`; the figures show only two representative joins.

## Results

| band | total | gain | phase | anisotropy residual | out of band |
|---|---:|---:|---:|---:|---:|
| 4 | 0.000402 | 0.000106 | 0.000133 | ~0 | 0.000163 |
| 5 | 2.070244 | 0.407363 | 1.308518 | ~0 | 0.354364 |
| 5.3 | 0.001568 | 0.000135 | 0.000369 | 0.000016 | 0.001049 |
| 7 | 0.673075 | 0.430686 | 0.137726 | ~0 | 0.104664 |
| 8 | 0.000070 | 0.000014 | 0.000018 | ~0 | 0.000038 |
| 10.3 | 0.019214 | 0.001233 | 0.010227 | 0.000038 | 0.007715 |

Gain versus phase changes with band: b10/b11 are strongly gain-dominated, b5 is strongly
phase-dominated, b6.5/b13 are phase-dominated, and b9 is nearly tied
(`E_gain = 0.186902`, `E_phase = 0.189671`). The b5 total is the largest canonical
failure (`2.070244`), while b10.3 combines a small gain error with a larger phase error
and out-of-band error.

`p20` PCA4 target `R^2` is 0.999 at b5 and 0.969 at b7 despite these errors. Across
advances, b8 phase energy rises from 0.00002 naturally to 2.57142 at `Delta=0.9*pi`.
Model total is below copy in 146/180 cells. Copy has `g=1`, zero out-of-band energy, and
maximum fractional anisotropy magnitude 0.00119.

Pass B matches §1 within `8.73e-8`; Pass A first-16 subsets match within `3.77e-8`.
Spearman joins are descriptive (`n=19` or `9`); exact values are in `associations.json`.
All numbers above are bound to `outputs/decomposition.json` and
`outputs/associations.json`; they were not regenerated for this documentation change.

## Figures

![Natural residuals](figs/natural_residuals.png)

*Absolute normalized components for canonical and all 19 bands. Anisotropy is a signed
residual, not an energy; numbers annotate small fractional-band values. Lower panels are
descriptive joins, not causal evidence.*

![Advance residuals](figs/advance_residuals.png)

*Stars mark natural continuation. The two copy curves nearly overlap; small
fractional-band anisotropy separates them. The lower panel is appendix material.*

## How to run

```bash
make checkpoints      # TimesFM 2.5 200M
make -C ../2_representation outputs/capacity.json outputs/decoding.json
make -C ../0_failure outputs/advance.json
make                  # this group: outputs + figures
make clean
```

From the repository root, `make -C experiments/1_residual` works after the frozen
artifacts exist. Defaults: context 512, horizon 32, batch 16, seed 0, tolerance `1e-5`.
Outputs are `outputs/{decomposition,associations}.json` and the two PNGs above. The
Makefile's `FROZEN` prerequisite encodes the build dependency on the representation
group; a missing frozen artifact is a build error, not a fallback.

## Scope and boundaries

- Natural continuations are in scope; real-world series, checkpoint trajectories, and
  training dynamics are not.
- The decomposition is exact for the fitted band basis. It describes where waveform
  error lies; it does not identify a mechanism or a causal site.
- `E_aniso` is a signed residual, not a norm; do not add it to the positive energies.
- Decodability joins are descriptive and do not show that the model uses the decoded
  quantity.
- No hidden states or probes are recomputed here, so a rerun of this group changes only
  the forecasts and their decomposition, not the representation artifacts.
