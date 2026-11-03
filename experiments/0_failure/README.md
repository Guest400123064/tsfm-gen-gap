# Group 0 — the failure

## TLDR

Pure-tone continuation fails on a structured set of integer bands, and working bands
also break under a controlled per-patch phase advance. This is the behavioral hook:
a strong TSFM fails on the simplest continuation of a pure tone while aggregate
benchmarks remain high.

## Experiments

- `scripts/census.py` — TimesFM, Chronos-Bolt, Timestral; integer + off-grid bands;
  16 phases; `r`, `khat`, `Δk`.
- `scripts/advance.py` — TimesFM broad sweep over integer/half-integer bands and
  per-patch advances; `r`, `Δk`.

## Results

TimesFM 2.5, 16 phases, unit-power tones: `r=1.015` (b4), `0.135` (b5), `0.992`
(b5.3), `0.124` (b7), `0.996` (b8), `0.007` (b15). The failure is selective and
non-monotone: the higher band b8 works while b7 fails, and off-grid b5.3 works while
b5 fails. We use `r<0.5` as the failure threshold; gray cases are b3 `0.765`, b6.5
`0.440`, b9 `0.377`, b12 `0.623`. Cross-model census and the broad advance sweep are
written by the same scripts (`census.json`, `advance.json`).

`advance.json`: the failing bands have band-specific preferred advances — b5 zero
`0.131` → best `Δ=2.094` `0.937`; b6 `0.006` → `5.236` `0.595`; b10 `0.007` →
`1.047` `0.675`; b14 `0.053` → `1.571` `0.681`. Working bands are not safe either:
b4 `1.017` → `0.051` at `Δ=2.618`; b8 `0.997` → `0.265` at `2.094`.

Cross-model `census.json`: Chronos-Bolt works at `{1,2,4,8}` and fails at
`b=3,5,6,7,9–15`; Timestral works at b4/b8 and the off-grid bands, but is mixed at
b5 (`0.56`), b7 (`0.23`), b10 (`0.22`), b15 (`0.06`). The lattice is model-specific;
the paper's main claim is TimesFM, and the cross-model table is appendix material.

## Figures

![Census](figs/census.png)

*Figure 0.1 — Pure-tone retention across bands for TimesFM 2.5, Chronos-Bolt, and
Timestral. The dashed line is the `r=0.5` failure threshold. TimesFM fails at
`b=5,6,7,9,10,11,13,14,15` while b4/b8 and the off-grid b5.3/b10.3 work; the lattice is
model-specific. Open grey markers mark `r<0.05`, where phase is weakly identified.*

![Advance heatmap](figs/advance_heatmap.png)

*Figure 0.2 — TimesFM retention over the full 31-band × 12-advance sweep. Each failing
band has a different preferred `Δ`; no single advance rescues all bands.*

![Advance curves](figs/advance_curves.png)

*Figure 0.3 — Retention vs `Δ/π` for selected bands. Working b4/b8 also dip at
intermediate advances, so `Δ=0` competence does not imply `Δ` robustness.*

## How to run

```bash
make checkpoints
make
make clean
```
