# Group 2 — full-waveform residuals

## TLDR

Natural failures do not share one output phenotype: some lose target-band energy, others
make phase errors or add out-of-band structure. The decomposition describes these errors;
it does not identify a repair or causal site.

## What it does

For prediction `ŷ` and target `y`, least-squares cos/sin projection gives the target-band
coefficients `ẑ` and `z`. Define `khat=ẑ/z`, `g=|khat|`, and `ψ=arg(khat)`. After
normalizing each window by `||y||²`,

```text
E_total = E_in + E_out
E_in    = E_gain + E_phase + E_aniso
E_gain  = (g−1)²
E_phase = 2g(1−cos ψ).
```

`E_aniso` is the signed in-band remainder, not an energy. `r=|ẑ|²/|z|²` is energy
retention and `Δk=|khat−1|` contains both gain and phase error. Phase averages are
circular; other entries report mean and population standard deviation over phases.

Pass A evaluates natural continuation on the shared 19 bands and 16 phases. Pass B uses
the same 19 bands, 16 phases, and all 20 advances. There is no separate nine-band or
32-phase protocol. The last-input-patch copy predictor is projected and normalized in
exactly the same way. Each cell must agree with the behavior artifact within `1e-5`.

The script joins per-band capacity and decoding scores and reports Spearman associations.
These are descriptive correlations over the same 19 bands, not independent samples for
causal inference.

## Results

At b5, total/gain/phase/out-of-band errors are 2.06990/0.40779/1.30781/0.35430; at b7
they are 0.67373/0.42948/0.13882/0.10543. Accurate b4 and b8 have total errors 0.000388
and 0.000072. Model total is below copy in 307/380 controlled cells.

All 380 controlled cells match behavior within `8.78e-8`; all 19 natural cells match
within `3.77e-8`. Ring fit and retention have Spearman `ρ=0.907` over the shared 19 bands.
Complete tables are in `outputs/decomposition.json`; associations are in
`outputs/associations.json`.

![Natural residuals](figs/natural_residuals.png)

![Advance residuals](figs/advance_residuals.png)

## How to run

```bash
make checkpoints
make
make clean
```

Defaults are context 512, horizon 32, batch 16, and seed 0. Inputs are the behavior,
capacity, and decoding JSONs. Outputs are the two JSONs and two PNGs above; hidden states
and probes are not recomputed here.
