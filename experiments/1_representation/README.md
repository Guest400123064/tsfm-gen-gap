# Group 1 — representation

## TLDR

Ring distortion tracks forecast failure, but predictive information remains decodable at
failing bands. Layer probes test whether this is only final-readout information; direct
perturbations then test whether the head responds to ring directions. Decodability alone
is not model use.

## What it does

All experiments use TimesFM 2.5, context/horizon 512/32, seed 0, and 16 uniformly spaced
initial phases. Natural stimuli are continuous pure tones. Controlled stimuli use

```text
x_j(τ) = sqrt(2) cos(2πbτ/32 + φ0 + jΔ),  j=0..15,
```

with the shared 19-band set and 20 advances `0,0.1π,..,1.9π`. The bands contain all
integers `1..15` and fixed near-integer contrasts `4.5,5.3,6.5,10.3`; no outcome-based
subset is used for fitting or evaluation. Dense geometry instead scans 150 bands
`0.1..15.0` to locate changes between analysis points.

- `geometry.py`: fit p0/p20 harmonic planes from phases 0,4,8 and evaluate all other
  phases; report ring `R²`, radius, conditioning, and adjacent-band plane angle.
- `capacity.py`: compare that landmark plane with PCA2/PCA4 target-phasor probes. PCA and
  regression are fit without the held-out phases.
- `decoding.py`: capture last-token p0/p5/p10/p15/p20 states on the deployed revin path.
  p0/p20 additionally retain all tokens for adjacent-token differences.
- `intervene.py`: add radial/tangent vectors to p20's last token and rerun the deployed
  head. Directions come from each band's fitted ring; magnitudes are
  `ε={0.01,0.05,0.1}` times its radius. Random in-plane, full-state, and plane-normal
  controls use `ε=0.05`. Baseline and zero-hook forecasts must match the unmodified path.
- `phase_advance_geometry.py`: at b4, compare p0/p5/p10/p15/p20 rings across fixed phase
  advances. It holds either the target phase or the last-patch phase fixed, and reports
  ring fit, plane angle, and center shift relative to natural continuation.

## Probe targets and splits

| target | outer split | quantity tested |
|---|---|---|
| `[cos φlast,sin φlast]` | leave one wrapped actual last phase out | phase availability |
| `[cos Δ,sin Δ]` | leave one advance out within band | dense/local advance interpolation |
| true next-window phasor | leave one advance out within band | target information beyond input state |
| integer target, `Δ=0` removed | same, on 19 advances | target information that cannot be copy |
| band identity | held-out initial phase; leave one band out | shared frequency code and transfer |

Each advance fold retains neighboring advances, so this is not sparse-grid or
out-of-range extrapolation. All probes use training-fold scaling and ridge with grouped
inner alpha selection; quadratic probes first apply train-fold PCA16. Outer PCA/scaling
are not refit inside inner CV, a documented limitation of this descriptive protocol.
Mean and fixed-seed target-shuffle controls accompany every family.

## Results

Dense p20 ring fits have median `R²=0.954` and minimum `-1.241`; p0 has median 0.995 and
minimum 0.968. At b5/b7 the p20 fits are 0.386/0.221, yet PCA4 target `R²` is 0.998/0.955.
A distorted low-dimensional ring therefore need not imply low probe capacity.

Across all 19 bands, p20 linear target `R²` is 0.469–0.953 and phase `R²` remains near
one. Advance decoding is less uniform: its range is -0.059–0.911. At p5, advance and
target ranges are 0.830–0.980 and 0.349–0.966, so information is not created only at the
last readout. On the 15 integer bands, removing `Δ=0` leaves mean target `R²=0.861` at
p5 and 0.783 at p20. This copy control does not turn dense interpolation into
out-of-distribution generalization.

The shared frequency probe does not transfer from p0 (`R²=0.001` held-out phase;
`-0.114` leave-one-band-out). At p20 the corresponding scores are 0.616 and 0.546.
These results describe this probe and grid, not every possible frequency code.

At `ε=0.05`, working b4/b5.3/b8 have nearly diagonal unit response, but failing bands
vary: b6 radial/tangent gains are 0.375/0.330 and tangent→phase 0.302; b7 is compressed;
b14 has substantial cross terms; b15 tangent→phase is -1.593. Random controls have
absolute mean response up to 0.089. All baseline and zero-hook differences are zero.

The full 19-band decoding and intervention tables are in `outputs/decoding.json` and
`outputs/intervention.json`. Probe scores support information presence, not where the
rotation is computed. Intervention supports only local, band-specific head response; it
is not a causal circuit or repair.

## Figures

![Geometry](figs/geometry.png)

![Capacity](figs/capacity.png)

![Decoding](figs/decoding.png)

![Layer probes](figs/layers.png)

![Intervention](figs/intervention.png)

![Phase-advance geometry](figs/phase_advance_geometry.png)

## How to run

```bash
make checkpoints
make
make clean
```

Artifacts are `outputs/{geometry,capacity,decoding,intervention,phase_advance_geometry}.json`
and the six PNGs above. All default grids are defined in `src/gap/data.py`; `--batch` controls inference
memory, not the evaluated sample.
