# Time Series Foundation Models Struggle on Circle Maps

### Frequency generalization gaps in time series foundation models

**Status**: 4-page workshop paper (AI4TS @ AAAI-27; 4 pages + optional appendix;
anonymous during review).

**TLDR**: Time series foundation models score highly on aggregate benchmarks, yet fail
catastrophically on a one-parameter family of conditional circle maps. They learn useful
low-dimensional phase geometry, but the geometry is neither clean nor sufficient: the
current phase is decodable, the phase advance is only partially decodable, and the
`Δ → next patch` map does not generalize across frequencies. Competence is a small
island. This is a generalization gap, not a capacity gap.

## Status

**Done**: E0 pure-tone census; E1 tokenizer/last-layer geometry; E2 broad advance sweep;
E3 P20 probe with capacity controls; E4 readout-subspace/many-to-one analysis; E7
sparse-diet raw toy; E8 sufficient-statistics probe. E5 (spectral sanity) and E6 (DFT
transport-only control) are appendix controls.

**Not done**: revin-aligned replication of E8; multi-seed robustness for E7/E8;
consolidated main figures; cross-model sufficient-statistics appendix; final writing.

**Exploratory, not in the paper**: the two-patch minimal-map experiment (E9).

## 1. The question

A pure tone is the simplest forecasting task there is. Given a clean context, continuing
it is a rotation in a two-dimensional phasor space. A competent model should be
near-perfect everywhere on this input. Instead, current TSFMs score highly on GIFT-Eval
and fail catastrophically on pure tones at bands such as `b=5,6,7,9,10,11,13,14,15`,
while nearby off-grid tones (`b=5.3,10.3`) and some integer bands (`b=4,8`) work.

The task is a **conditional circle map**:

```text
z_{t+1} = e^{iΔ} z_t,        Δ = 2πb (mod 2π)
```

A pure tone is parameterized by band `b` (cycles per 32 samples), amplitude `A`, phase
`φ`, and per-patch advance `Δ`. The sufficient statistics for forecasting are
`(A, φ, Δ)`; two consecutive patches are enough to identify them in principle. Learning
the task therefore requires two things:

1. a **geometry** that represents the phasor state, and
2. a **map** that extracts `Δ` from context and applies it to the next patch.

This paper asks which of the two fails. The short answer is: the model learns a useful
but imperfect geometry, and the geometry is not sufficient for a stable conditional map.
The working set is a small island inside an elementary function class; aggregate
benchmarks do not expose the gap.

**Contributions**

- A band- and advance-resolved census of the failure on TimesFM 2.5.
- Evidence that the model learns a low-dimensional phase geometry, but not a clean one:
  phase order often survives while the ring shape is distorted.
- A separation of two failure axes: **in-plane distortion** and **readout misalignment**.
- Sufficient-statistics probes showing that phase is decodable, `Δ` is only partially
  decodable, and the `Δ → target` map does not generalize to held-out advances.
- A controlled toy showing that a sparse frequency diet reproduces
  "ring present, readout fails," and that transport-only DFT models solve the copy task.

## 2. What the model does learn

### 2.1 A low-dimensional phase code, with distortions

The tokenizer is close to a clean 2-D phasor analyzer. Across the 299-band sweep, the
held-out harmonic `R²` of the 32-phase family has median `0.996` and minimum `0.941`.

The last layer is more interesting. It retains a low-dimensional phase code, and on many
bands the phase order is preserved, but **not all rings are well learned**. The
last-layer harmonic `R²` has median `0.959` but minimum `-1.033`; `b=7` is `0.252` while
`b=8` is `0.995`. At some failures the phase family still has a well-defined order while
the ring is visibly distorted; at others the angular map itself is broken.

The right statement is therefore not "every band has a clean ring." It is:

> The model learns a useful low-dimensional phase code, but the code is distorted at a
> subset of bands; a clean ring is not guaranteed.

### 2.2 Distortion and misalignment are different axes

Two failure modes must not be conflated:

- **In-plane distortion.** The last-layer phase family is not a clean harmonic circle:
  the angular map is warped, the radius varies with phase, or the code expands beyond
  two dimensions. This mainly hurts **phase readout** (`arg(khat)`, `Δk`) and the
  harmonic `R²`.
- **Readout misalignment.** The last-layer ring plane `P20` is not the plane the head
  reads, `R_b`. Energy is projected outside the head's rank-2 subspace. This mainly
  hurts **energy retention** `r`.

The two can co-occur; a band can have a clean ring and still be misaligned, or a
distorted ring that is still readable. The geometry is useful, but "the ring exists" is
not sufficient for a good forecast.

### 2.3 The tokenizer-to-last-layer map is band-specific

For each working band, a 2×2 linear map from tokenizer ring coordinates to last-layer
ring coordinates fits well. But there is no shared linear map across bands: even among
working bands, leave-one-band-out prediction is far worse than in-sample (20–50× in the
earlier analysis). The map is trajectory-dependent and frequency-conditioned.

Takeaway: the model does learn useful structure — a low-dimensional phase code and a
band-specific transport — but the geometry is not uniformly clean. This sets up the
central question: are these structures sufficient for the map?

## 3. What the structure is not sufficient for

### 3.1 Phase is there; `Δ` is partial; the map is not

Probing the last-block state `P20` (TimesFM 2.5, bands `4,5,8,5.3`, advances
`0,π/6,...,π`, 16 phases):

| band | phase `R²` | advance cosine | target `R²` |
|---|---:|---:|---:|
| b4 | 0.999 | 0.745 | 0.619 |
| b5 | 0.999 | 0.624 | **-0.106** |
| b8 | 0.999 | 0.802 | 0.643 |
| b5.3 | 1.000 | 0.433 | **-0.238** |

- The **current phase** is almost perfectly decodable from `P20`.
- The **advance** is only partially decodable; the probe is leave-one-advance-out, so
  this is not memorization of a seen `Δ`.
- The **target coefficient** does not generalize to a held-out advance at `b=5` or
  `b=5.3`; the map `Δ → next patch` is not linearly recoverable.

This is the precise sense in which the internal mapping is broken: the state contains
phase and partial advance information, but not a stable conditional map.

### 3.2 The advance response is band-specific

A broad sweep of 15 integer plus 16 half-integer bands against 12 advances shows that
the model does not implement a single `Δ → output` function:

- At `Δ=0`, the integer working bands are bright and the integer failures are dark.
- Each failing band has its own preferred advance: `b5` peaks near `2π/3`, `b6` near
  `5π/3`, `b10` near `π/6`, `b14` near `π/2`; no single advance rescues all bands.
- Working bands `b4/b8` also lose retention at intermediate advances.
- Natural off-grid tones and artificial phase-modulated contexts with the same `Δ`
  can behave differently; the intra-patch frequency/leakage matters.

The response is band-specific and non-monotonic. It is a learned phase-advance response,
not a generic real-time estimate of `Δ` from context.

### 3.3 The readout uses a rank-2 slice of a higher-dimensional code

A full linear probe can decode the target coefficient from the 1280-dimensional `P20`
state at every band, but this is an oracle. Capacity-controlled probes show:

- working bands: two principal components suffice;
- failing bands: two components are not enough, and four recover most of the target
  (`PCA4 R² > 0.94`), with eight close to the full probe.

The preserved phase code at failures is therefore roughly four-dimensional, while the
head's small-signal readout is rank-2. The head sees only a slice. This is consistent
with the misalignment axis and with many-to-one readout: different states can map to
similar outputs, but the head does not have access to the full preserved code.

### 3.4 Controlled evidence

- A raw-waveform toy trained on the sparse diet `{4,8}` reproduces the pattern:
  `b=4,8` forecast near-perfectly, `b=5,6,7` collapse (`r≈0.004`) while the last-layer
  ring `R²` stays high (`0.85–0.96`). A rectangular-to-Hann input window does not rescue
  the unsupported bands.
- A transport-only DFT model (fixed analysis/synthesis, learnable transformer) solves the
  copy task perfectly at every coupling strength. The failure is therefore not in the
  transport alone; learned analysis/synthesis or coverage is involved.

Takeaway: the model's structures are real and useful, but they are not sufficient for a
stable conditional circle map. The failure is a map/generalization failure, not a
missing representation.

## 4. Implications

- **Benchmark blindness.** The failure occupies a structured subset of an elementary
  function class (specific bands and advances), not a generic OOD region. Aggregate
  scores such as GIFT-Eval can be high while the conditional map is not learned.
- **Local interpolation is not generalization.** The model works for seen bands and
  advances, but its response is band-specific; the probes do not support a smooth map
  to unseen frequencies. "Works on the benchmark" and "learned the map" are different
  claims.
- **Evaluate conditional-map competence.** A useful evaluation should probe state
  readability and frequency extrapolation directly, not only average forecast error.
- **This is a diagnosis, not a fix.** We do not propose a repair; the point is that the
  gap is larger and more structured than a single bad frequency or a single bad
  architecture choice.

## 5. Scope and limitations

- We study pure tones, not real-world series; the probe is deliberately minimal and is
  not a benchmark claim.
- The main FM evidence is TimesFM 2.5; the cross-model census is appendix material.
- The probes are linear; a nonlinear probe could recover more, but the phase probe is
  already near-perfect, so the target failure is not a generic capacity artifact.
- The FM probe uses a direct forward pass; the deployed forecast applies internal revin.
  The sufficient-statistics numbers should be replicated on the revin-aligned path.
- The toy is small; it demonstrates the ring-present/readout-fail pattern, not a full
  mechanism.
- We do not claim circuit-level localization or a data-side causal explanation for the
  FM's training distribution.

## 6. Figures and experiment map

| Slot | Claim | Experiments | Status |
|---|---|---|---|
| Fig. 1 | Phenomenon: high benchmark scores, catastrophic pure-tone failure; conditional circle map schematic | E0 | data done; assembly TODO |
| Fig. 2 | Geometry is there but distorted; distortion vs misalignment; band-specific map | E1 | data done; consolidation TODO |
| Fig. 3 | Map is not: sufficient statistics, band-specific advance, rank-2 readout | E2, E8, E3/E4 | data done; consolidation TODO |
| Table 1 | Summary of probe/toy evidence | E7, E8 | data done; formatting TODO |
| Appendix | Full census, atlas, PM controls, probe capacity, readout geometry, spectral/DFT controls | E0–E8 | mostly done; cross-model TODO |

## 7. Repository layout

- `README.md` — the paper skeleton (this document).
- `docs/README.md` — document inventory and status.
- `docs/related_work_draft.md` — related-work survey.
- `docs/interp_tools_review.md` — interpretability-tooling review.
- `src/gap/` — the probe harness (`data.py`, `model.py`, `probe.py`, `utils.py`).
- `experiments/` — numbered experiments; each subfolder has a README, Makefile, scripts,
  outputs, and figures.

## 8. Roadmap

1. Consolidate E1/E2/E3/E4/E8 into the three main figures and one table.
2. Replicate the sufficient-statistics probe on the revin-aligned forecast path.
3. Add multi-seed robustness for the probe and toy numbers.
4. Write the 4-page main text; move controls to the appendix.
5. Cross-model appendix: TimesFM main, Chronos-Bolt/Timestral supporting.
