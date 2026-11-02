# Time Series Foundation Models Struggle on Circle Maps

### Frequency generalization gaps in time series foundation models

**Status**: 4-page workshop paper (AI4TS @ AAAI-27; 4 pages + optional appendix;
anonymous during review).

**TLDR**: Time series foundation models score highly on aggregate benchmarks, yet fail
catastrophically on a basic pure-tone continuation task (next 32 samples). They learn
useful low-dimensional phase geometry, but the geometry is neither clean nor sufficient:
the current phase is decodable, the phase advance is only partially decodable, and the
`Δ → next 32 samples` map does not generalize across frequencies. Competence is a small
island. This is a generalization gap, not a capacity gap.

## Status

**Done**: E0 pure-tone census; E1 tokenizer/last-layer geometry; E2 broad advance sweep;
E3 P20 probe with capacity controls (needs the control refactor in PLAN §2.1); E4
readout-subspace/many-to-one analysis; E7 sparse-diet raw toy; E8 sufficient-statistics
probe. E5 (spectral sanity) and E6 (DFT transport-only control) are appendix controls.

**First run (inconclusive)**: E10 probe-based predictor. A linear probe decodes the last
phase and advance from P20 and synthesizes the next 32 samples. `r` is phase-blind (all
1.0) by construction, so `dk` is the relevant metric; the probe does not uniformly beat
the model (`b5: 0.82 vs 0.41`; `b8: 0.43 vs 0.92`). A better (amplitude-aware / nonlinear
/ shared) probe is needed before this supports a strong sufficiency claim.

**Not done**: E3 control refactor (p0/P20 capacity, train-fold PCA, within-band PCA,
band/phase shuffle); dense-`Δ` E8 and intervention; fair E10; revin-aligned replication
of E8/E10; multi-seed robustness; aliasing control (E11, appendix); consolidated main
figures; cross-model sufficient-statistics appendix; final writing.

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
when we add a non-trivial per-patch phase advance (`Δ=π/4`), it degrades
(`r≈0.68`, alignment `0.72→0.33`, plane cosine `0.25`). This is a controlled,
information-sufficient shift: the context still contains the phase and the advance. It
is partly OOD, but a foundation model with sufficient context should perform the
simplest induction; a small transformer trained on this task should be able to.

A broad sweep of 15 integer plus 16 half-integer bands against 12 advances shows the
failure is broad and structured, not a single bad band:

- each failing band has its own preferred advance (`b5≈2π/3`, `b6≈5π/3`, `b10≈π/6`,
  `b14≈π/2`); no single advance rescues all bands;
- working bands `b4/b8` also lose retention at intermediate advances;
- natural off-grid tones and artificial phase-modulated contexts with the same `Δ` can
  behave differently.

The behavioral conclusion is: the model does not implement a single stable `Δ → output`
function. We use this as a stress test, not as a claim that all OOD must work.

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

- **Tokenizer**: close to a clean 2-D phasor analyzer. Across 299 bands, the held-out
  harmonic `R²` of the 32-phase family has median `0.996` and minimum `0.941`.
- **Last layer**: retains a low-dimensional phase code, but **not all rings are clean**.
  The harmonic `R²` has median `0.959`, minimum `-1.033`; `b=7` is `0.252`, `b=8` is
  `0.995`. Phase order can survive while the ring shape is distorted.
- **Transport**: each working band has its own 2×2 tokenizer→last map; there is no
  shared linear map across bands (leave-one-band-out is far worse than in-sample).

### 2.3 Two error-correlated geometry axes

- **In-plane distortion.** The last-layer phase family is not a clean harmonic circle:
  the angular map is warped, the radius varies with phase, or the code expands beyond
  two dimensions. This mainly hurts phase readout (`arg(khat)`, `Δk`, harmonic `R²`).
- **Readout misalignment.** The last-layer plane `P20` is not the plane the head reads,
  `R_b`. Energy is projected outside the head's rank-2 subspace. This mainly hurts
  energy retention `r`.

These are separate axes; a band can have a clean ring and still be misaligned, or a
distorted ring that remains readable. The geometry is useful, but "the ring exists" is
not sufficient for a good forecast.

### 2.4 The head reads a rank-2 slice

The head's small-signal readout is rank 2 (the `R_b` plane), and different states can
reach the same output (many-to-one). This is the anatomy of the readout bottleneck;
Section 3.2 quantifies how much of the preserved code the head can see.

The next question is whether the information needed for the map is present in the state
at all.

## 3. Probing the information

### 3.1 Phase is there; `Δ` is partial; the map is not

Probing the last-block state `P20` (bands `4,5,8,5.3`, advances `0,π/6,...,π`, 16
phases):

| band | phase `R²` | advance cosine | target `R²` |
|---|---:|---:|---:|
| b4 | 0.999 | 0.745 | 0.619 |
| b5 | 0.999 | 0.624 | **-0.106** |
| b8 | 0.999 | 0.802 | 0.643 |
| b5.3 | 1.000 | 0.433 | **-0.238** |

- The **current phase** is almost perfectly decodable from `P20`.
- The **advance** is only partially decodable; this is leave-one-advance-out, not
  memorization of a seen `Δ`.
- The **target coefficient** does not generalize to a held-out advance at `b=5` or
  `b=5.3`; the `Δ → next 32 samples` map is not linearly recoverable.

The collapse is therefore **not informational in the simple sense**: the state contains
phase and partial advance information. But representation alone is not enough: the
conditional map is not a stable, generalizable function.

### 3.2 The full probe is an oracle; the head uses a slice

A full linear probe decodes the target coefficient from the 1280-dimensional `P20` at
every band, but this is an oracle. Capacity-controlled probes show:

- working bands: two principal components suffice;
- failing bands: two components are not enough, and four recover most of the target
  (`PCA4 R² > 0.94`), with eight close to the full probe.

The preserved code at failures is roughly four-dimensional, while the head's
small-signal readout is rank-2. The head sees only a slice. This is consistent with
many-to-one readout and with the misalignment axis.

### 3.3 Can decoded statistics drive a predictor?

The strongest information-preservation test is constructive. Train separate probes to
decode the sufficient statistics from `P20`:

```text
b_hat, φ_hat_T, Δ_hat  =  probes(P20)
x_hat(t) = sqrt(2) cos(2π b_hat t/32 + φ_hat_T + Δ_hat)
```

If this **probe-based predictor** forecasts the failing bands with high `r`/low `Δk`,
then the information is present and sufficient for a predictor; the model's failure is
not an information loss but a failure to learn/use the function. If the predictor also
fails, the information is not sufficient or the probes cannot extract it.

The experiment is E10. A first linear version is **inconclusive**: `r` is phase-blind
(all 1.0), so the relevant metric is `Δk`. The probe predictor's `Δk` is `0.40` (b4),
`0.82` (b5), `0.43` (b8), `0.59` (b5.3), versus the model's `0.33`, `0.41`, `0.92`,
`0.55`. It helps at b8 but is worse at b5; a better (amplitude-aware / nonlinear /
shared) probe is needed before this supports a strong sufficiency claim. The probe is
supervised and therefore an oracle readout; it tests sufficiency, not whether the
model's own head could learn it.

### 3.4 Controls live in the appendix

The raw-waveform toy (E7), the DFT transport-only control (E6), and the spectral sanity
check (E5) are appendix controls. They support the interpretation but do not carry the
main claim.

## 4. What this means

- **Benchmark blindness.** The failure occupies a structured subset of an elementary
  function class, not a generic OOD region. Aggregate scores such as GIFT-Eval can be
  high while the conditional map is not learned.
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
- Probes are linear; a nonlinear probe could recover more, but the phase probe is
  already near-perfect, so the target failure is not a generic capacity artifact.
- The FM probe uses a direct forward pass; the deployed forecast applies internal revin.
  The sufficient-statistics numbers should be replicated on the revin-aligned path.
- The toy is small; it demonstrates the pattern, not the full mechanism.
- No circuit-level localization or data-side causal explanation for the FM's training
  distribution.

## 6. Figures and experiment map

| Slot | Claim | Experiments | Status |
|---|---|---|---|
| Fig. 1 | Formalization; benchmark scores; pure-tone failure; working band under phase advance; broad advance map | E0, E2 | data done; assembly TODO |
| Fig. 2 | Anatomy; tokenizer/last geometry; distortion vs misalignment; band-specific map; rank-2 readout | E1, E4 | data done; consolidation TODO |
| Fig. 3 | Probing: phase/Δ/target; capacity control; probe-based predictor | E3, E8, E10 | E3/E8 done; E10 first run inconclusive |
| Table 1 | Summary of probe/toy evidence | E8, E10 | E8 done; E10 first run |
| Appendix | Full census, atlas, PM controls, probe capacity, readout geometry, spectral/DFT/toy controls | E0–E10 | mostly done; improve E10 |

## 7. Repository layout

- `README.md` — the paper skeleton (this document).
- `docs/README.md` — related work, positioning, and the contribution audit.
- `docs/references.md` — full bibliography with links.
- `docs/paper/` — AAAI-27 LaTeX source, style files, and figures.
- `src/gap/` — the probe harness (`data.py`, `model.py`, `probe.py`, `utils.py`).
- `experiments/` — numbered experiments; each subfolder has a README, Makefile, scripts,
  outputs, and figures.

## 8. Roadmap

1. Refactor E3 controls: p0/P20 capacity, train-fold PCA, within-band PCA, band/phase
   shuffles, target-trained probe, one causal projection.
2. Refactor E8: dense-`Δ` grid, input-only/band-only baselines, leave-one-phase vs
   leave-one-`Δ`, target-trained probe, one intervention.
3. Improve E10: decode band and amplitude, compare to an end-to-end ridge and to the
   head, report phase error/`Δk` rather than `r`.
4. Replicate E8/E10 on the revin-aligned forecast path; add multi-seed robustness.
5. Add the patch-aliasing control (E11, appendix) before claiming the lattice pattern is
   not aliasing.
6. Consolidate E1/E2/E3/E4/E8/E10 into the three main figures and one table.
7. Write the 4-page main text; move controls to the appendix.
8. Cross-model appendix: TimesFM main, Chronos-Bolt/Timestral supporting.
