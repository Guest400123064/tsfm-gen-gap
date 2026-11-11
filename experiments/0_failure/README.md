# Group 0 — behavior

## TLDR

Natural continuation varies strongly with band: 93/126 fractional bands and 6/15 integer
bands reach `r≥0.5`. The dense sweep reveals broad but incomplete rotation behavior;
neither frequency nor integer status determines failure.

## What it does

For patch `j=0..15` and within-patch time `τ=0..31`, the input is

```text
x_j(τ) = sqrt(2) cos(2πbτ/32 + φ0 + jΔ).
```

The target continues this rule for 32 samples. Natural continuation uses
`Δ=2πb (mod 2π)`; `Δ=0` copies the last patch. Each patch has unit power.

- `census.py`: TimesFM 2.5, Chronos-Bolt, and Timestral on the shared 19-band analysis
  set and 16 phases. TimesFM/Bolt use context 512; Timestral uses 8192, so this is
  behavioral replication, not a controlled architecture comparison.
- `advance.py`: TimesFM 2.5 on all 141 one-decimal bands `1.0..15.0`, 20 advances
  `0,0.1π,..,1.9π`, and 16 phases. This dense grid is the discovery sweep; no bands are
  selected from its outcomes. Context/horizon are 512/32, seed 0.

The shared analysis set used downstream contains every integer `1..15` plus fixed
near-integer contrasts `4.5,5.3,6.5,10.3`. The six bands in the curve figure illustrate
successful/failing integer and fractional cases; they do not define the sample.

Each cell averages `r=|ẑ|²/|z|²` and `Δk=|ẑ/z−1|` over phases, where `z` is the
least-squares target-band coefficient. It also stores phase scatter and normalized
waveform MSE. The analytic copy reference is `r=1`, `Δk=|exp(iΔ)−1|`.

## Results

At natural advance, 99/141 cells have `r≥0.5`; 59/141 pass both `r≥0.5` and `Δk≤0.2`.
The joint count is 36/59/87 at `Δk≤0.1/0.2/0.3`, so these are descriptive cuts, not a
natural boundary. Band index correlates with `r` (`ρ=-0.546`) and `Δk` (`ρ=0.568`).
Fractional-band copy has median `r=0.305`: the model does not generally copy input.

| band | natural `Δ/π` | `r` | `Δk` | waveform MSE |
|---|---:|---:|---:|---:|
| 4 | 0 | 1.015 | 0.013 | 0.00039 |
| 5 | 0 | 0.135 | 1.309 | 2.06990 |
| 5.3 | 0.6 | 0.992 | 0.019 | 0.00157 |
| 7 | 0 | 0.124 | 0.751 | 0.67373 |
| 8 | 0 | 0.996 | 0.005 | 0.00007 |
| 10.3 | 0.6 | 0.943 | 0.105 | 0.01925 |

![Census](figs/census.png)

![Advance heatmap](figs/advance_heatmap.png)

![Advance curves](figs/advance_curves.png)

## How to run

```bash
make checkpoints
make
make clean
```

Artifacts are `outputs/{census,advance}.json` and the three PNGs above. `--batch`
controls inference batch size; no raw predictions are stored.
