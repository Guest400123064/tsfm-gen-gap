# Experiment 0 — pure-tone failure census

## TLDR

All three models fail at b7 but work at the higher-frequency b8. Together with a
shared working off-grid example (b4.5), this rules out a monotone "higher frequency is
harder" explanation; the failure pattern is band- and model-specific.

## What it does

- Probes `b = 1..15` plus off-grid `4.5, 5.3, 6.5, 10.3`, 16 phases each, with
  unit-power tones `x(t) = sqrt(2) cos(2π b t / 32 + φ)`; horizon 32.
- Context 512 for TimesFM and Bolt, 8192 for Timestral (its native pretraining context).
- Scores median forecasts with `r = |khat|²`, `khat`, and `delta_k = |khat - 1|`.
- Models: `google/timesfm-2.5-200m-pytorch`, `amazon/chronos-bolt-base`, and
  `mistralai/Timestral-209M`.

## Results

Every main panel uses the same bands: working b8, working off-grid b4.5, and failing
b7. Retention at b8/b4.5/b7 is 0.996/0.847/0.124 for TimesFM, 0.973/0.837/0.005 for
Bolt, and 1.002/0.982/0.226 for Timestral.

![forecast examples](figs/forecast_examples.png)

One consolidated metric view shows energy and explicit phase error; open grey phase
markers indicate weak identification at `r < 0.05`.

![energy and phase errors](figs/retention_vs_band.png)

Appendix galleries show every probed band at phase zero; all 16 phases remain in the
metrics and saved predictions. Off-grid does not guarantee success: Bolt b6.5/b10.3
also fail.

![TimesFM gallery](figs/appendix_timesfm.png)
![Bolt gallery](figs/appendix_bolt.png)
![Timestral gallery](figs/appendix_timestral.png)

Rerunning the original 15 integer bands changed mean retention by at most `2e-7`.
Full numbers are in `outputs/census.json`.

## How to run

```bash
make checkpoints   # download model repos into the HF cache
make               # census + main figures + appendix galleries (PNG)
```

Overrides:

```bash
make MODELS=timesfm BANDS=4.5,7,8 N_PHASE=4 BATCH=4
make CTX_TIMESTRAL=512
make clean
```

Raw predictions are in `outputs/census.npz`; plotting does not rerun inference. Shared
AAAI dimensions, colors, and typography live in `src/gap/plotting.py`. Run `uv sync`
first if `../../.venv` is missing.
