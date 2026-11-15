# Group 3 — appendix controls

## TLDR

Appendix controls that support the main text without carrying its claim: a patch-spectrum
sanity check, a rectangular-window aliasing null, and a sparse-band `SimTFM` toy
reproduction. The redesigned toy trains on broad rotations rather than copy. Across three
seeds it learns those rotations at the two training bands but does not transfer them to
held-out bands. It is a sparse-support boundary condition, not a reproduction of TimesFM's
interleaved failures. The old window-sweep toy numbers and maintained DFT toy are withdrawn.

## What it does

- `scripts/spectral.py`: per-patch coefficient advance and DFT spectra for
  `b = 4, 5, 5.3, 6, 8` at 8192 samples.
- `scripts/aliasing.py`: simple rectangular-window leakage proxy at the bands used by
  the main experiment.
- `scripts/toy.py`: a minimal sparse-support transformer trained on bands `{4,8}` with
  random phases and broad per-patch phase advances, then evaluated on natural and
  controlled continuations.

The DFT-feature control (`dft.py`, `dft.json`, `dft.png`) has been removed from the
maintained experiment. `_archive/` is local reference only and is not used as evidence.

## Toy design

The toy asks whether a minimal model trained on only two bands can reproduce the
coexistence seen in TimesFM: non-uniform natural forecasts, a usable last-layer state,
and decodable next-window phase information. It is not a model of TimesFM's training
data or algorithm.

### Stimuli

Each patch has 32 samples. A sequence of 16 patches plus a 32-sample target is

```text
x_j(tau) = sqrt(2) cos(2*pi*b*tau/32 + phi + j*Delta)
```

where `j` indexes patches and `tau` indexes samples inside a patch. `Delta` is the total
per-patch phase advance, measured modulo `2*pi`. Natural continuation is
`Delta = 2*pi*b mod 2*pi`; `Delta = 0` repeats the last patch (copy).

### Training data

- Bands: `{4, 8}` only.
- Phase `phi`: uniform on `[0, 2*pi)`.
- Per-patch advance `Delta`: uniform on `[0, 2*pi)`, sampled independently for each
  sequence and then held constant across that sequence's patches.
- Context 512 samples (16 patches), horizon 32 samples (one patch).
- No window sweep and no window blending.

Because `Delta` is broad and is almost surely not the natural advance (`0` for both
training bands), the model must infer the rotation from the context and advance the
last patch by it. Training on natural integer bands alone would let a copy rule solve
the task at `Delta = 0`; the broad advance distribution removes that shortcut. The exact
`Delta = 0` copy case has probability zero in training and is included as a reference
point in the controlled evaluation grid.

### Evaluation splits

| split | bands | advances | phases | fold |
|---|---|---|---|---|
| natural | integers `1..15`, plus `5.3, 10.3` | natural `2*pi*b mod 2*pi` | 16-point fixed grid | leave-one-phase-out within band |
| controlled | `4, 5, 5.3, 7, 8, 10.3` | 20 points, `0 : 0.1*pi : 1.9*pi` | same 16-point grid | leave-one-advance-out within band |

Bands `4,8` are training bands; the other natural and controlled bands are held out.
Training draws continuous random phases, so the fixed evaluation phase grid is
effectively unseen (probability zero of exact reuse). This tests phase interpolation,
not extrapolation beyond the training phase support.

The controlled grid separates two confounds. It includes training and held-out bands,
and within each band it varies `Delta` continuously, so a model that merely copies the
last patch is distinguishable from one that applies the requested rotation. The natural
advance of every controlled band lies on the 20-point grid (`Delta=0` for integers,
`Delta=0.6*pi` for `5.3` and `10.3`).

### Model and optimisation

`SimTFM` with hidden size 64, 4 attention heads, 2 causal blocks, a GLU patch embedding,
and a SiLU residual output head. Patch size 32, context 16 patches, horizon one patch.
Adam with learning rate `1e-3`, batch 64, 2000 steps, no architecture search. The loss
is MSE on the last predicted patch only. Default seeds are `0,1,2`; every reported
quantity is computed per seed so seed variability is visible.

### Metrics and probe protocol

- `r`: energy retention at the stimulus band, phase-blind.
- `dk = |khat - 1|`: complex-amplitude error including phase error (`0` perfect, `1`
  blank, `2` sign flip).
- `ring_r2`: last-layer harmonic ring fit from three phase landmarks, evaluated on the
  remaining phases.
- Target phasor decode: linear ridge on the last-token state, predicting the true next-
  window complex coefficient `[Re z, Im z]`. The natural split holds out one phase at a
  time within a band; the controlled split holds out one advance at a time within a
  band. Scaling and ridge `alpha` are selected on training folds only.
- Controls: training-fold mean, one fixed-seed shuffled target, and per-seed spread.

The toy does not add a quadratic probe. Decodability here means the state contains the
information, not that the forecast head uses it.

## Spectral control

Integer bands advance by `0` and occupy a single DFT bin. `b=5.3` advances by
`1.885 = 2*pi*0.3` rad per patch and leaks into neighbouring bins. This is a consistency
check for the patch measurement, not an explanation of TimesFM's failures.

## Aliasing as a simple alternative explanation

A rectangular-window leakage proxy is a candidate simple explanation for the observed
band pattern. It assigns zero leakage to all integer bands and about `0.25` to `5.3` and
`10.3`. It therefore predicts failure for the two fractional bands that actually work
and predicts success for the failing integer bands. This naive proxy does not explain
the observed failure set. It does not rule out other aliasing or tokenizer mechanisms,
and it is not evidence about the model's internal computation.

## Results

`spectral.json`: integer bands have zero per-patch advance and a single-bin spectrum;
`b=5.3` has advance `1.885` rad and neighbour-bin leakage.

`aliasing.json`: the leakage proxy flags `5.3/10.3` (`~0.25`) and gives `0` for the
integer bands, including the failing ones. The proxy is a null control.

`toy.json`: all three seeds learn natural continuation at training bands 4 and 8:
retention ranges from `0.994` to `1.014`, and `dk` from `0.014` to `0.033`. Their
controlled curves retain low `dk` across the full 20-advance grid, so success is not
phase-blind copying. At held-out bands 5, 5.3, 7, and 10.3, natural retention is only
`0.0009–0.0177`. Controlled leave-one-advance-out target decoding is high at training
bands (`R^2=0.999`) but weak and seed-dependent at held-out bands (`-0.415` to `0.533`),
with shuffle scores near zero. Natural and controlled metrics at the same band/advance
agree within `1e-6`; the figure uses `dk`, not phase-blind retention, for controlled curves.

### What the toy can and cannot support

It shows that this minimal model can learn broad rotations at its two training bands while
failing to transfer them to held-out bands. It does **not** reproduce TimesFM's interleaved
successes and failures: the toy failure boundary coincides with the training-band support.
It is therefore a boundary condition on sparse-support training, not a mechanistic replica.

It cannot establish TimesFM's training data, algorithm, training dynamics, or causal
mechanism. High natural target decoding at integer bands is not copy-controlled and is not
used as evidence of task computation at held-out bands. Probe decodability is not model use.
The spectral and aliasing controls are consistency checks, not mechanism claims.

## Figures

![Spectral](figs/spectral.png)

*Figure 3.1 — Left: measured per-patch coefficient advance vs `2*pi*frac(b)`. Integer
bands have zero advance; `b=5.3` has `1.885` rad. Right: mean patch spectrum for `b=4`
(single bin) and `b=5.3` (leakage into neighbouring bins).*

![Toy](figs/toy.png)

*Figure 3.2 — Top: natural retention and state target/ring fits across bands; bottom:
controlled phasor error `dk` versus per-patch advance for training and held-out bands.
The model learns rotations at training bands but does not transfer them to held-out bands.*

![Aliasing](figs/aliasing.png)

*Figure 3.3 — Rectangular-window leakage proxy. It flags the fractional bands `5.3/10.3`,
which actually work, and gives zero for the failing integer bands; this proxy does not
predict the observed failure set and does not rule out other aliasing mechanisms.*

## How to run

```bash
make                       # spectral + aliasing + full toy (3 seeds, 2000 steps)
make SEEDS=0,1 STEPS=1000  # override seeds or steps
make clean
```

A cheap smoke test that does not overwrite the maintained artifact:

```bash
.venv/bin/python experiments/3_appendix/scripts/toy.py \
  --seeds 0 --steps 5 --output /tmp/toy-smoke.json
```

Artifacts are `outputs/{spectral,toy,aliasing}.json` and the PNGs above. The toy's
semantics checks (copy at `Delta=0`, rotation by `exp(i*Delta)`, natural advances on the
grid, finite batches) run before training and fail fast.
