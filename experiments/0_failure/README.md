# Group 0 — behavior

## TLDR

TimesFM 2.5 natural continuation varies strongly with band. Frequency and integer status
are associated with failure, but neither determines it: 93/126 fractional bands and 6/15
integer bands reach `r≥0.5`. Canonical b4/b8/b5.3 are accurate; b5/b7 fail.

## What it does

- `census.py`: TimesFM, Chronos-Bolt, and Timestral pure-tone continuation on 19 bands
  with 16 phases.
- `advance.py`: TimesFM 2.5, context 512, horizon 32, 141 bands (`1.0:0.1:15.0`) ×
  20 advances (`0:0.1π:1.9π`) × 16 phases, seed 0. Each cell reports mean/std `r` and
  `Δk`, complex mean `khat`, absolute phase error/scatter, and normalized full-waveform
  MSE. No raw prediction arrays are stored.

`Δ` is total per-patch advance. Natural continuation is extracted at
`Δ=2πb (mod 2π)`; `Δ=0` is repeated-patch copy, including at fractional bands. The
analytic copy baseline has `r=1` and `Δk=|exp(iΔ)-1|` and requires no inference.

## Results

At natural advance, median `r=0.718`, median `Δk=0.227`, and median waveform MSE is
`0.0697`. At the descriptive cuts, 99/141 cells have `r≥0.5`; 59/141 have `r≥0.8`; and
59/141 have `Δk≤0.2`. A total of 59/141 pass both `r≥0.5` and `Δk≤0.2`.

The joint count depends on the cut: `36/59/87` cells pass `r≥0.5` with
`Δk≤0.1/0.2/0.3`. The sweep shows broad but incomplete success. It does not define a
natural boundary.

Frequency and integer status both correlate with failure. Fractional bands pass
`r≥0.5` in 93/126 cases; integer bands pass in 6/15 (Fisher exact `p=0.014`). Band
index correlates with `r` (Spearman `ρ=-0.546`) and `Δk` (`ρ=+0.568`). Exceptions such
as b5 vs b5.3 and b7 vs b8 remain.

| band | natural `Δ/π` | `r` | `Δk` | waveform MSE |
|---|---:|---:|---:|---:|
| 4 | 0 | 1.015 | 0.013 | 0.00039 |
| 5 | 0 | 0.135 | 1.309 | 2.06990 |
| 5.3 | 0.6 | 0.992 | 0.019 | 0.00157 |
| 7 | 0 | 0.124 | 0.751 | 0.67373 |
| 8 | 0 | 0.996 | 0.005 | 0.00007 |
| 10.3 | 0.6 | 0.943 | 0.105 | 0.01925 |

Natural retention ranges from `0.0066` (b6) to `1.0336` (b2.4); `Δk` ranges from
`0.00188` (b6.4) to `1.309` (b5). At fractional-band copy stimuli (`Δ=0`), median
`r=0.305` and `Δk=1.119`, so the model does not copy the last patch in general.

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
