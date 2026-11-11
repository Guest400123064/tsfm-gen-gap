# Time Series Foundation Models Struggle on Circle Maps

### Frequency generalization gaps in time series foundation models

**Status**: 4-page workshop paper (AI4TS @ AAAI-27; anonymous during review).

## Notation

- Each patch has $k=32$ samples. Band $b$ is cycles per patch and $\Delta$ is the phase
  advance between patches. Natural continuation has $\Delta=2\pi b\pmod{2\pi}$; $\Delta=0$
  repeats the last patch.
- Tokenizer output is `p0`; `pN` is transformer block $N$. Probes use last-token states.
- $r=|\hat z|^2/|z|^2$ is target-band energy retention. $\Delta k=|\hat z/z-1|$ includes
  gain and phase error. Residual energies are normalized by target energy;
  $E_{\mathrm{aniso}}$ is a signed remainder, not an energy.
- “Failing” means natural $r<0.5$ for descriptive figures. Sensitivity is reported; this
  threshold does not define a natural boundary.

## Abstract

Pure-tone continuation is a simple test of context-conditioned forecasting: the next
patch is a phase rotation of the last. We use this known function class to study where a
time series foundation model succeeds and fails, with TimesFM 2.5 as the main case study.
A dense controlled sweep finds broad but incomplete success, interleaved across frequency
and integer status. Exact waveform residuals show that failures have different gain,
phase, and out-of-band signatures. Last-block rings are often distorted at failing bands,
yet target information remains decodable, including before the last layer and after
removing integer-band copy cases. Direct local perturbations test whether the head still
responds to ring directions. The result is a structured function-class gap, not a binary
loss of all task information. We present a diagnostic account, not a causal circuit or a
repair.

## 1. Behavior

For input patch $j=0,\ldots,15$ and within-patch time $\tau=0,\ldots,31$,

```text
x_j(τ) = sqrt(2) cos(2π b τ/k + φ0 + jΔ).
```

The target continues this rule for 32 samples. Its phasor is
$z_{T+1}=e^{i\Delta}z_T$. The sufficient inputs are therefore $(b,\phi_T,\Delta)$, but
integer-natural continuation is also copy. The advance grid is necessary to distinguish
these explanations.

`experiments/0_failure` contains a three-model census on 19 bands and a TimesFM sweep over
141 bands, 20 advances, and 16 phases. Context/horizon are 512/32. The census is behavioral
replication: Timestral uses a longer context, so this is not a controlled architecture
comparison.

Across 141 natural cells, 99 have $r\geq0.5$ and 59 pass both $r\geq0.5$ and
$\Delta k\leq0.2$. The latter count is 36/59/87 at $\Delta k$ cuts 0.1/0.2/0.3.
Fractional bands pass the retention cut in 93/126 cases, integer bands in 6/15. Frequency
and integer status are associated with failure, but b5/b5.3 and b7/b8 are direct
counterexamples to either as a sufficient explanation.

All downstream analyses use one grid: every integer `1..15` plus fixed near-integer
contrasts `4.5,5.3,6.5,10.3`, 16 phases, and 20 advances. The six bands 4, 5, 5.3, 7, 8,
and 10.3 are display examples only; they do not select the experimental sample.

**Conclusion.** Success on some pure tones does not imply competence on this elementary
rotation family.

## 2. Full-waveform residuals

`experiments/2_residual` projects prediction and target onto the exact least-squares
cos/sin basis and decomposes normalized error as

```text
E_total = E_in + E_out
E_in    = E_gain + E_phase + E_aniso.
```

Natural and controlled-advance passes use the same 19 bands, 16 phases, and 20 advances.
The copy predictor passes through the same projector. Every cell is checked against the
behavior artifact within $10^{-5}$.

The decomposition shows no single failure phenotype: gain, phase, and out-of-band errors
vary by band and advance. Descriptive joins with geometry and probes also use the same
19 bands. Out-of-band energy is the part a target-band phasor correction cannot reach; it
is not a bound on hidden-state interventions.

**Conclusion.** The failure is heterogeneous at the waveform level, so a single residual
signature cannot explain it.

## 3. Geometry and information

`experiments/1_representation` first asks whether the state retains phase geometry. Dense
geometry covers 150 bands with the same 16 phases. Harmonic planes are fit from phases
0, 4, and 8 and evaluated on all other phases. PCA2/PCA4 probes provide a capacity
contrast.

Dense p20 ring fits have median $R^2=0.954$ and minimum $-1.241$. At b5/b7 the ring fits
are 0.386/0.221, while PCA4 target $R^2$ is 0.998/0.955. A distorted ring can therefore
retain high probe capacity.

Controlled decoding uses the full 19-band advance grid and p0/p5/p10/p15/p20 states on the
deployed revin path. Advance and true-target probes leave one advance out; phase probes
leave out wrapped actual last-patch phase. Integer-band target controls remove $\Delta=0$.
All probes include mean and shuffle controls. PCA, scaling, and ridge use training-fold
rows; outer preprocessing is not refit inside inner alpha CV.

Across all bands, p20 target $R^2$ is 0.469–0.953. Advance decoding is less uniform
(-0.059–0.911). At p5 the corresponding ranges are 0.349–0.966 and 0.830–0.980, so the
information is not created only at final readout. Removing copy at integer bands leaves
mean target $R^2=0.783$ at p20. This is dense/local interpolation on a fixed grid, not
out-of-range extrapolation or evidence of model use.

**Conclusion.** Geometry, information availability, and forecast behavior are distinct.

## 4. Local response

The intervention experiment adds radial or tangential perturbations to p20's last token,
then reruns the deployed head. Every analysis band is tested at three magnitudes, with
random in-plane, full-state, and plane-normal controls. Baseline and zero-hook paths must
match the unmodified forecast.

Working b4/b5.3/b8 show nearly diagonal unit response, but b6 is compressed, b14 has
substantial cross terms, and b15 has tangent→phase response -1.593. Random-control mean
responses reach absolute value 0.089; baseline and zero-hook differences are zero.

These interventions establish only local causal response with band-dependent gain. They
do not identify a circuit, exclude band-specific lookup mappings, or provide a repair.

## 5. Appendix controls

`experiments/3_appendix` contains spectral and rectangular-window aliasing controls and a
three-seed raw-waveform toy. The toy trains on bands `{4,8}` with random phases and broad
random advances, then evaluates the shared grid. It learns controlled rotations at the
training bands but does not transfer target decoding or forecasts to held-out bands. It
is a minimal sparse-support reproduction, not evidence about TimesFM's training data or
cause. The DFT side experiment is no longer maintained evidence.

## 6. Scope and conclusion

- This is a controlled function-class study, not a real-world benchmark comparison.
- Probe claims are limited to the tested states, targets, grid, and splits. Decodability is
  not use; only intervention supports local response.
- Residuals and geometry associations are descriptive. No training-dynamics, universal
  mechanism, or repair claim is made.
- Controlled generative tasks are measurement instruments: independent band, phase, and
  advance controls expose structure hidden by aggregate benchmark scores.

The contribution is a complete diagnostic chain from failure to residual phenotype,
geometry, information, and local response. The absence of a fix is a result boundary, not
a missing section.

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

For the dependency order, run representation before residual or use its Makefile inputs.
Shared harness code is in `src/gap/`. Each experiment README specifies its stimuli,
splits, controls, and artifacts. `experiments/_archive/` is untracked historical material,
not paper evidence.
