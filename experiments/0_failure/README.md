# Group 0 — behavior

## TLDR

TimesFM 2.5 natural continuation is strongly band-dependent, not an integer/off-grid
dichotomy. Median retention is `0.718` across 141 bands; 99 reach `r≥0.5`, but only 59
combine `r≥0.5` with `Δk≤0.2`. Canonical b4/b8/b5.3 are accurate, whereas b5/b7 fail.

## What it does

- `census.py`: TimesFM, Chronos-Bolt, and Timestral pure-tone continuation, 16 phases.
- `advance.py`: TimesFM 2.5, context 512, horizon 32, 141 bands (`1.0:0.1:15.0`) ×
  20 advances (`0:0.1π:1.9π`) × 16 phases, seed 0. Each cell reports mean/std `r` and
  `Δk`, complex mean `khat`, absolute phase error/scatter, and normalized full-waveform
  MSE. No raw prediction arrays are stored.

`Δ` is total per-patch advance. Natural continuation is extracted at
`Δ=2πb (mod 2π)`; `Δ=0` is repeated-patch copy, including at fractional bands. The
analytic copy baseline has `r=1` and `Δk=|exp(iΔ)-1|` and requires no inference.

## Results

At natural advance, median `r=0.718`, median `Δk=0.227`, and median waveform MSE is
`0.0697`; 99/141 cells have `r≥0.5`, 59/141 have `r≥0.8`, and 59/141 have `Δk≤0.2`.
Among 126 fractional bands, 93 have `r≥0.5` and 55 have `r≥0.8`; only 6/15 integer bands
have `r≥0.5`. These descriptive cuts show broad but incomplete off-grid success and
non-universal integer failure.

| band | natural `Δ/π` | `r` | `Δk` | waveform MSE |
|---|---:|---:|---:|---:|
| 4 | 0 | 1.015 | 0.013 | 0.00039 |
| 5 | 0 | 0.135 | 1.309 | 2.06990 |
| 5.3 | 0.6 | 0.992 | 0.019 | 0.00157 |
| 7 | 0 | 0.124 | 0.751 | 0.67373 |
| 8 | 0 | 0.996 | 0.005 | 0.00007 |
| 10.3 | 0.6 | 0.943 | 0.105 | 0.01925 |

Natural retention ranges from `0.0066` (b6) to `1.0336` (b2.4); `Δk` ranges from
`0.00188` (b6.4) to `1.309` (b5). At fractional-band copy stimuli (`Δ=0`), median model
`r=0.305` and `Δk=1.119`, so the model does not generically copy the last patch.

## Figures

![Census](figs/census.png)

*Cross-model pure-tone behavioral replication; open grey phase markers indicate `r<0.05`.*

![Advance heatmap](figs/advance_heatmap.png)

*Complete appendix-ready grid with retention, phasor error, and waveform error. Open
white circles mark natural continuation. Numeric axes and unclipped error scales.*

![Advance curves](figs/advance_curves.png)

*Canonical main-paper panels at `b=4,5,5.3,7,8,10.3`; orange diamonds mark natural
continuation and grey dashed lines show the analytic copy reference.*

## How to run

```bash
make checkpoints
make
make clean
```

Artifacts are `outputs/{census,advance}.json` and the three PNGs above. Defaults are
fixed in the scripts; `--batch` controls inference batch size.
