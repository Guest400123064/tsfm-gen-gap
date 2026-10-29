# Experiment 1 — pretrained patch-embedding geometry

## TLDR

TimesFM tokenizer pure tones are accurately described by a landmark-solved harmonic ring:
held-out `R²` has median `0.996`, and frequency organization is continuous. The last
layer retains most phase structure but reorients it with weaker cross-frequency
continuity. At the tokenizer, power primarily scales ring radius as `sqrt(power)`.

## What it does

- Sweeps 299 bands (`b=0.1..15`, step `0.05`) and 32 phases at unit power, capturing the
  tokenizer and final Transformer block. Deep inputs use 512-sample continuous context;
  the final patch has the same local phase as the tokenizer input.
- Solves `h(phi) = c + a*cos(phi) + b*sin(phi)` from phases `0`, `pi/2`, and `pi`.
  Tests reconstruction on every other phase, including `3pi/2`; no regression is fit.
  `R²=1` is a perfect ring, `R²=0` is no better than predicting the ring center, and
  negative values are worse. Plane agreement is the principal cosine between two fitted
  harmonic planes: `1` is the same plane, `0` is orthogonal.
- Measures held-out harmonic `R²`, top-two variance share, radius, center/landmark path
  continuity, adjacent-plane agreement, and tokenizer-to-last plane agreement.
- Separately sweeps nine bands over powers `1e-4..1e2` at the tokenizer.

## Results

Tokenizer median top-two share is `0.999`; harmonic `R²` has median `0.996` and minimum
`0.941`. At the last layer, median `R²` is `0.959`, but the minimum is `-1.033`. For
example, b7 has deep `R²=0.252`, versus `0.995` at b8.

![ring atlas](figs/ring_atlas.png)

All tokenizer centers and landmarks have adjacent-frequency nearest neighbors. Median
adjacent-plane cosine falls from `0.996` at the tokenizer to `0.822` at the last layer;
median tokenizer-to-last plane cosine is `0.139`. PCA is fitted only to landmarks and
then applied to centers, preserving a common coordinate system.

![frequency trajectories](figs/frequency_trajectories.png)

![frequency continuity](figs/frequency_continuity.png)

Across the power sweep, radius log-log slopes are `0.4998..0.5012`; plane agreement with
unit power stays above `0.9974`, and harmonic `R²` stays above `0.969`. Centers move at
high power, so radial scaling does not describe the entire uncentered embedding.

![power scaling](figs/power_scaling.png)

## How to run

```bash
make checkpoints
make
make LO=4 HI=9 STEP=0.01 N_PHASE=32  # denser local sweep
make figs/power_scaling.png           # power only
make clean
```

Defaults: `LO=0.1 HI=15 STEP=0.05 N_PHASE=32`. Outputs are `geometry.json/npz`,
`power.json/npz`, and four PNG figures. All measurements are inference-only.
