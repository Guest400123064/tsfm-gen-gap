# Experiment 0 — pure-tone failure census

## TLDR

TimesFM 2.5, Chronos-Bolt, and Timestral all lose most of the tone energy at some
integer bands while other bands remain predictable. Forecast traces show both energy
collapse and phase errors; the failure set is model-specific rather than universal.

## What it does

- Probes integer bands `b = 1..15`, 16 phases each, with unit-power tones
  `x(t) = sqrt(2) cos(2π b t / 32 + φ)`; horizon 32.
- Context 512 for TimesFM and Bolt, 8192 for Timestral (its native pretraining context).
- Scores median forecasts with energy retention `r = |khat|²`, complex amplitude ratio
  `khat`, and phase-aware error `delta_k = |khat - 1|`.
- Models: `google/timesfm-2.5-200m-pytorch`, `amazon/chronos-bolt-base`, and
  `mistralai/Timestral-209M`.

## Results

Representative working/failing pairs use phase zero: TimesFM b4/b5, Bolt b2/b5, and
Timestral b4/b10. Grey traces are context, black is actual, and color is forecast.
Context/actual show the analytic continuous tone; forecasts join the discrete model outputs.

![forecast examples](figs/forecast_examples.png)

The second view separates energy retention from mean absolute phase error
`mean |arg(khat)|`. Phase is weakly identified when `r < 0.05`, so those points are open
grey markers rather than emphasized results.

![energy and phase errors](figs/error_decomposition.png)

The full census includes phase variation (error bars) and `delta_k`:

![pure-tone retention](figs/retention_vs_band.png)

Examples: TimesFM retains 1.015 at b4 but 0.135 at b5; Bolt retains 0.997 at b2 but
0.075 at b5; Timestral retains 0.959 at b4 but 0.223 at b10. Full numbers are in
`outputs/census.json`.

## How to run

```bash
make checkpoints   # download model repos into the HF cache
make               # census + all figures (300 dpi PNG and vector PDF)
```

Overrides:

```bash
make MODELS=timesfm BANDS=4-6 N_PHASE=4 BATCH=4
make CTX_TIMESTRAL=512
make clean
```

Raw predictions are in `outputs/census.npz`; diagnostics replot them without rerunning
inference. Shared AAAI column sizes, colors, and typography live in
`src/gap/plotting.py`. Run `uv sync` first if `../../.venv` is missing.
