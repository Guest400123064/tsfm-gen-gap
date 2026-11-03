# Time Series Foundation Models Struggle on Circle Maps

### Frequency generalization gaps in time series foundation models

**Status**: 4-page workshop paper (AI4TS @ AAAI-27; 4 pages + optional appendix;
anonymous during review).

**TLDR**: TimesFM 2.5 scores highly on aggregate benchmarks, yet fails on a basic
pure-tone continuation task (next 32 samples) at a structured set of integer bands. It
learns a useful low-dimensional phase code at most bands: phase is linearly decodable,
`Δ` is weak at some bands, and the target coefficient is not recovered at `b=5/5.3` by a
linear probe. The failure is a readout/map gap, not a simple information-loss gap. The
claim is scoped to the probed checkpoint and stimulus distribution.

## Status

**Done**: group 0 census (TimesFM + cross-model) and advance sweep; group 1 geometry and
readout; group 2 capacity and sufficient-statistics probes; group 3 spectral, DFT, raw
toy, and aliasing controls.

**Partial**: E10 probe-based predictor is still a first run. `r=1` is guaranteed by
construction, so `Δk` is the relevant metric; the probe does not uniformly beat the
model (`b5: 0.73 vs 0.41`; `b8: 0.41 vs 0.91`). A better (amplitude-aware / nonlinear /
shared) probe is needed before this supports a strong sufficiency claim.

**Not done**: E3 control refactor (within-band PCA, band/phase shuffle, target-trained
probe, causal projection); dense-`Δ` E8 and intervention; fair E10; multi-seed
robustness; consolidated main figures; cross-model sufficient-statistics appendix; final
writing.

**Exploratory, not in the paper**: the two-patch minimal-map experiment (E9).

## 1. The function class and the failure

### 1.1 Formalization

Let `x_j ∈ R^k`, `k=32`, be the `j`-th input patch. For a pure tone,

```text
x_j(τ) = A cos(2π b τ/k + φ_j),    φ_j = φ_0 + jΔ
```

The model receives a context `X = (x_1, …, x_T)`. We evaluate the next `h=32` samples
`x_{T+1}[0:h]`, not a single scalar. In phasor coordinates `z_j = A e^{iφ_j}`, the phase
at the start of the target window is

```text
z_{T+1} = e^{iΔ} z_T.
```

The basic continuation case is `Δ = 2πb (mod 2π)`. The general family allows `Δ` to be
independent of `b`; call it a **context-conditioned rotation family** on a 2-D phasor,
with an `h`-sample waveform readout. "Circle map" is the phase-only reduction, not the
full object.

**Horizon convention.** `h=32` is one TimesFM input-patch length. It is not TimesFM's
native output patch: TimesFM 2.5 predicts a 128-step output patch (4 input patches), so
our target is the first quarter of that output. Chronos-Bolt uses input patch 16 and a
64-step output; Timestral uses input patch 32 and a 1,024-step output. We therefore say
"next 32 samples", not "next patch", unless we name the model's native output patch.

The sufficient statistics for the next `h` samples are `(b, φ_T, Δ)`; two consecutive
patches identify them in principle. A model that learns this family should produce the
next `h` samples from context, not memorize a finite set of `(b, Δ)` pairs.

### 1.2 Pure-tone continuation fails

TimesFM 2.5 scores highly on GIFT-Eval yet fails on pure-tone continuation at
`b=5,6,7,9,10,11,13,14,15`, while `b=4,8` and nearby off-grid `b=5.3,10.3` work. The
failure is not a simple high-frequency effect: `b=8` works and `b=7` fails; `b=5.3`
works and `b=5` fails.

### 1.3 Working bands are not safe

The working set is not a safe island. `b=4` continues almost perfectly (`r≈1.01`), but
when we add a non-trivial per-patch phase advance (`Δ=π/3`), it degrades (`r≈0.66` in
the maintained sweep). This is a controlled, information-sufficient-in-principle shift:
the context still contains the phase and the advance. It is a patch-boundary phase jump,
hence OOD relative to continuous series; a foundation model with sufficient context
might still be expected to perform the induction, but that is an expectation, not a
result.

A broad sweep of 15 integer plus 16 half-integer bands against 12 advances shows the
failure is broad and structured, not a single bad band:

- each failing band has its own best advance (`b5≈2π/3`, `b6≈5π/3`, `b10≈π/3`,
  `b14≈π/2`); no single advance rescues all bands;
- working bands `b4/b8` also lose retention at intermediate advances;
- natural off-grid tones and artificial phase-modulated contexts with the same `Δ` can
  behave differently.

The behavioral conclusion is: the response is band-specific and non-monotone, and is
consistent with a continuity prior; we use this as a stress test, not as a claim that
all OOD must work.

**Toy-model slot (appendix).** `SimTFM` trained on next-patch prediction over this family
reproduces the "ring present, readout fails" pattern (E7); the full grid is appendix
material. It does not carry the main claim.

## 2. Anatomy: analyzer, transport, readout

### 2.1 A common three-stage structure

A forecasting model can be decomposed into:

1. **Analyzer / tokenizer**: input patch → internal representation.
2. **Context aggregation + routing/transport**: tokens → contextualized representation.
3. **Readout head**: latent → next waveform patch.

This structure is shared by patched decoder TSFMs (TimesFM; Chronos) and by recent
efficient forecasters (e.g., TinyCast; Reverso). The paper focuses on **TimesFM 2.5**: a
standard decoder-only patched transformer pretrained on GiftEvalPretrain, Wikimedia,
Google Trends, and synthetic data. It is trained on next-output-patch prediction with
input patch 32 and output patch 128 (4 input patches per output); our 32-sample target is
the first quarter of that output. We need a fixed checkpoint because the
readout-subspace analysis is defined by its head weights; cross-model census is appendix
material.

### 2.2 What the internal geometry looks like

- **Tokenizer**: close to a clean 2-D phasor analyzer. Across 150 bands (0.1 spacing),
  the held-out harmonic `R²` of the 32-phase family has median `0.996` and minimum
  `0.972`.
- **Last layer**: retains a low-dimensional phase code, but **not all rings are clean**.
  The harmonic `R²` has median `0.959`, minimum `-1.033`; `b=7` is `0.252`, `b=8` is
  `0.995`. Phase order can survive while the ring shape is distorted.
- **Transport**: an earlier analysis found each working band has its own 2×2
  tokenizer→last map (leave-one-band-out much worse than in-sample); this is not yet
  re-run in the maintained harness and is appendix material.

### 2.3 Two error-correlated geometry axes

- **In-plane distortion.** The last-layer phase family is not a clean harmonic circle:
  the angular map is warped, the radius varies with phase, or the code is not a clean
  2-D ellipse. This co-varies with phase readout (`arg(khat)`, `Δk`, harmonic `R²`), but
  the causal link is not established.
- **Readout misalignment.** The last-layer plane `P20` is not the plane captured by the
  band-matched residual linearization `R_b`. This co-varies with energy retention `r`;
  `b=4` has only ~52% ring energy in `R_b` and still forecasts perfectly, so alignment
  is not sufficient.

These are separate descriptive axes; a band can have a clean ring and still be
misaligned, or a distorted ring that remains readable. The geometry is useful, but "the
ring exists" is not sufficient for a good forecast.

### 2.4 The head's rank-2 linearization

The band-matched residual path has two output coefficients, so its linearization is
rank 2 **by construction**. It is a diagnostic, not a discovered bottleneck; the local
Jacobian is the better alignment measure. Section 3.2 quantifies how much of the
preserved code this linearization captures.

The next question is whether the information needed for the map is present in the state
at all.

## 3. Probing the information

### 3.1 Phase is linearly decodable; `Δ` is weak; target is not recovered

Probing the last-block state `P20` (bands `4,5,8,5.3`, advances `0,π/6,...,π`, 16
phases):

| band | phase `R²` | advance cosine | target `R²` |
|---|---:|---:|---:|
| b4 | 0.999 | 0.745 | 0.619 |
| b5 | 0.999 | 0.624 | **-0.106** |
| b8 | 0.999 | 0.802 | 0.643 |
| b5.3 | 1.000 | 0.420 | **-0.221** |

- The **current phase** is almost perfectly decodable from `P20`.
- The **advance** is above a constant-mean baseline (`.387`) only at b4/b8; at b5.3 it
  is essentially at baseline (`.420`). This is leave-one-advance-out, not memorization
  of a seen `Δ`.
- The **target coefficient** is not recovered by this linear probe at `b=5` or `b=5.3`
  (`R²=-0.106/-0.221`), while it is positive at `b=4/b=8` (`0.619/0.643`). The
  `Δ → next 32 samples` map is not linearly recovered **at the failing bands** by this
  probe family; this is not a universal statement about all bands.

The collapse is therefore **not a simple information-loss result**: a linear readout of
`P20` recovers phase and, at some bands, partial advance information. But representation
alone is not enough: the conditional map is not recovered as a stable linear function.

### 3.2 The full probe is an oracle; capacity and geometry carry the signal

A full linear probe decodes the target coefficient from the 1280-dimensional `P20` at
every band, but this is an oracle; `p0` already gives a clean 2-D code (`landmark2d=1.000`
at every band). The informative contrast is capacity and geometry at `P20`:

- `b=5` is **2-D but misaligned**: `PCA2=0.962`, `PCA4=0.999`, yet the model `r=0.139`.
- `b=7/b=9/b=10` are **not 4-D**: the landmark plane reads `0.932/0.973/0.896` while
  PCA2 reads `0.702/0.953/0.699`; PCA2 is not the ring plane at b7/b10.
- `b=6/b=11/b=15` need a ~4-D code (`PCA4=0.981/0.975/0.942`); `b=14` is intermediate
  (`PCA2=0.909`); `b=13` is ambiguous under the three-landmark fit.
- `b=4/b=8` have a clean 2-D code but only ~50% of the ring energy lies in the
  band-matched residual readout plane; they still forecast perfectly. Misalignment
  co-varies with failure but is not sufficient for it.

The band-matched residual linearization is rank 2 **by construction** (two output
coefficients). We use it as a diagnostic, not as a discovered bottleneck; the local
Jacobian is the better alignment metric. "The head sees only a slice" is too strong:
`b=4` is a counterexample to sufficiency of the alignment story.

### 3.3 Can decoded statistics drive a predictor?

A constructive probe-based predictor is **appendix material**, not main evidence. It
decodes phase and `Δ` and synthesizes the next 32 samples with the true band and
amplitude, so `r=1` by construction; only `Δk` is informative. It is worse than the
model at `b=4/5/5.3` and better only at `b=8` (probe `Δk` `0.414/0.730/0.665/0.409` vs
model `0.345/0.405/0.534/0.912`). It cannot support a sufficiency claim without decoding
band and amplitude and adding end-to-end/head comparisons.

### 3.4 Controls live in the appendix

The raw-waveform toy (E7), the DFT control (E6), the spectral sanity check (E5), and
the aliasing control (E11) are appendix consistency checks; they do not carry the main
claim. The toy has no readout probe, the DFT control uses a different (diagonal) basis,
and the aliasing control tests only a rectangular-window leakage proxy.

## 4. What this means

- **Benchmark blindness.** The failure occupies a structured subset of an elementary
  function class, not a generic difficulty ordering. Aggregate scores such as GIFT-Eval
  can be high while the conditional map is not recovered by a linear probe.
- **Local interpolation is not generalization.** The model works for seen bands and
  advances, but its response is band-specific; the probes do not support a smooth map to
  unseen frequencies.
- **Evaluate conditional-map competence.** Evaluation should probe state readability and
  frequency extrapolation directly, not only average forecast error.
- **This is a diagnosis, not a fix.** We do not propose a repair. The gap is larger and
  more structured than a single bad frequency or architecture choice.
- **Open questions.** We have not identified the circuits that implement the map, nor
  the cause of the distortion/misalignment; the appendix contains preliminary controls,
  but no complete theory of the generalization gap.

## 5. Scope and limitations

- Pure tones only; the probe is deliberately minimal, not a benchmark claim.
- TimesFM 2.5 is the main model; cross-model census is appendix material.
- Probes are linear; a nonlinear/product readout could recover more. The near-perfect
  phase probe rules out a generic capacity explanation for phase, not for the target
  coefficient.
- The maintained FM probes capture `P20` through the deployed `decode` path with
  per-patch revin (`revin=True`); the raw-forward path is not the primary analysis.
- The toy is small; it demonstrates the pattern, not the full mechanism.
- No circuit-level localization or data-side causal explanation for the FM's training
  distribution.

## 6. Figures and experiment map

| Slot | Claim | Group | Status |
|---|---|---|---|
| Fig. 1 | Formalization; benchmark scores; pure-tone failure; working band under phase advance; broad advance map | `0_failure` | census + advance done |
| Fig. 2 | Anatomy; tokenizer/last geometry; distortion vs misalignment; band-specific map; rank-2 linearization | `1_anatomy` | geometry/readout done |
| Fig. 3 | Probing: phase/Δ/target; capacity control | `2_probing` | capacity/stats done |
| Table 1 | Summary of probe evidence | `2_probing` | E8 done; E10 appendix |
| Appendix | Full census, atlas, PM controls, probe capacity, readout geometry, spectral/DFT/toy/aliasing, E10 | `2_probing`, `3_appendix` | all controls run |

## 7. Repository layout

- `README.md` — the paper skeleton (this document).
- `docs/README.md` — related work, positioning, and the contribution audit.
- `docs/references.md` — full bibliography with links.
- `docs/paper/` — AAAI-27 LaTeX source, style files, and figures.
- `src/gap/` — shared harness (`backends.py`, `data.py`, `geometry.py`, `model.py`,
  `probe.py`, `utils.py`).
- `experiments/` — four groups (`0_failure`, `1_anatomy`, `2_probing`, `3_appendix`);
  each has a README, Makefile, scripts, outputs, and figures. `experiments/_archive/`
  keeps the pre-refactor numbered experiments.

## 8. Roadmap

1. Add group 0 copy/zero/analytic baselines and a fine off-grid sweep around 5 and 7–8;
   add a divisibility/aliasing predictor.
2. Add group 2 controls: four-landmark least-squares, within-band PCA, band/phase
   shuffle, target-trained probe, one causal projection.
3. Add group 2 E8 controls: dense-`Δ` grid, input-only/band-only baselines,
   leave-one-phase vs leave-one-`Δ`, intervention.
4. Keep E10 in the appendix; decode band and amplitude only if it is promoted.
5. Consolidate group 0/1/2 into the three main figures and one table; group 3 stays in
   the appendix.
6. Write the 4-page main text; keep the appendix controls. Cross-model appendix:
   TimesFM main, Chronos-Bolt/Timestral supporting.
