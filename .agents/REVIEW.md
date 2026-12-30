# REVIEW — claims vs artifacts

> Historical audit snapshot from 2026-11-08 against commit `8b5697c`, kept for provenance
> only. Many items below were resolved after this review (the LaTeX draft is no longer a
> placeholder, and `docs/blog/` is no longer maintained). See
> `docs/paper/CameraReady2027.tex` and the current READMEs for current status.

**Date:** 2026-11-08
**Scope:** current [README.md](../README.md), [PLAN.md](PLAN.md), the four maintained
experiment groups, [docs/README.md](../docs/README.md), and the paper source.
**Status:** working document; all findings open.
**Commit reviewed:** `8b5697c` (working tree clean except untracked
`experiments/_archive/`).

**Severity.** P0 = must fix before paper text/submission; P1 = evidence, control, or figure issue that weakens a claim; P2 = reproducibility, docs, or hygiene.

**Method.** Read the current code and artifacts, independently recomputed counts,
medians, identities, and associations from the JSONs, inspected the generated figures,
and ran the local validation suite. No TimesFM inference was rerun for this review.

```
pytest -q        # 105 passed
ruff check .     # pass
ty check         # pass
```

## Verdict

The new **descriptive core is supported**: the 2,820-cell behavior sweep, the
geometry/capacity numbers, the decoding ranges, and the residual decomposition all
reproduce from the committed artifacts.

The current README overclaims in three places: it says failures are **not explained by
integer/fractional or frequency**, it says failing bands can have **well-ordered ring
geometry**, and it presents the **quadratic/token-difference** results as if they
supported a general conclusion. The first two are contradicted by the data; the third
is incomplete.

Two further issues block a clean paper: [docs/README.md](../docs/README.md) still
asserts the old `R_b`/rank-2/52%/E10 story, and the `1_representation` figures are older
than the plotting code and do not match the current JSON.

## Claim support matrix

| Area | Claim as written | Status | Key evidence |
|---|---|---|---|
| Sec 1 | 141 bands × 20 advances × 16 phases = 2,820 cells | **Supported** | 2,820 cells, 16 phases each, 141 natural/copy cells |
| Sec 1 | median `r=0.718`, `Δk=0.227`, MSE `0.0697` | **Supported** | exact recomputation from `advance.json` |
| Sec 1 | 99/141 `r≥0.5`; 59/141 `r≥0.8`; 59/141 `Δk≤0.2` | **Supported** | exact counts |
| Sec 1 | 93/126 fractional vs 6/15 integer pass `r≥0.5` | **Supported** | exact counts |
| Sec 1 | canonical b4/5/5.3/7/8/10.3 table | **Supported** | all six values match |
| Sec 1 | fractional-copy median `r=0.305`, `Δk=1.119` | **Supported** | fractional copy cells only |
| Sec 1 | failure is *not explained by* integer/fractional or frequency | **Overclaimed** | Fisher p=0.0137; Spearman(b,r)=−0.546; monotone binned medians |
| Sec 1 | “only 59/141 jointly pass” | **Supported with caveat** | cut-dependent: 36–87 joint passes depending on `Δk` cut |
| Sec 2 | geometry/capacity numbers | **Supported** | p0/P20 medians/minima and b5/b7 capacities match |
| Sec 2 | P20 decoding ranges 0.995–1.000 / 0.517–0.911 / 0.602–0.953 | **Supported** | exact range from `decoding.json` |
| Sec 2 | old b5/b5.3 linear-target null did not replicate | **Supported with caveat** | dense interpolation, not the old sparse extrapolation |
| Sec 2 | PCA-16 quadratic probing “not uniformly better” | **Weak control** | worse at all nine; shuffle −0.4145; not nested with the full-state linear baseline |
| Sec 2 | token differences “do not consistently improve” | **Incomplete** | `p20_diff` linear never improves; `p20_diff` quadratic is positive 8/9 and beats p20 quadratic at 5/9; `p0_diff` quadratic 0.999 at b5.3/b10.3 |
| Sec 2 | frequency held-out-phase 0.615/0.537; LOBO 0.341/0.024 | **Supported numerically; negative result** | P20 does not transfer across bands |
| Sec 2 | failing forecasts coexist with well-ordered ring geometry | **Not supported** | ring R² 0.21–0.43 at b5–b10, -1.03 at b15; ρ(ring R², r)=0.912 |
| Sec 3 | exact decomposition identities and b5/b7/b5.3/b10.3 numbers | **Supported** | identities <1e-9; consistency gates pass |
| Sec 3 | b5 phase-dominant, b7 gain-dominant | **Supported** | b5 1.309 vs 0.407; b7 0.431 vs 0.138 |
| Sec 3 | “dominant component differs across failures” | **Supported with caveat** | b5/b13 phase; b6/b7/b10/b11/b14/b15 gain; b9 tied |
| Sec 3 | `E_aniso` as fractional-band anisotropy | **Terminology issue** | can be negative (advance min −0.00326) |
| Sec 3 | 146/180 model below copy; copy reference checks | **Supported** | exact recomputation |
| Docs | [docs/README.md](../docs/README.md) as current positioning | **Contradicts current README** | still asserts `R_b`, rank-2, 52%, E10 |
| Paper | [AnonymousSubmission2027.tex](../docs/paper/AnonymousSubmission2027.tex) | **Placeholder** | still the AAAI template |

## Findings

### R-01 — P0 — “well-ordered ring geometry” is contradicted by the ring fits

**Locations:** [README.md:17](../README.md#L17) (abstract),
[README.md:139](../README.md#L139) (Sec 2 core conclusion).

**Claim as written:**

> Failing forecasts can coexist with **well-ordered ring geometry** and strong held-out
> decodability.

**Evidence:**

- P20 harmonic ring `R²` at failing bands: b5 `0.426`, b6 `0.205`, b7 `0.252`,
  b10 `0.187`, b15 `-1.033`.
- Working bands: b4 `0.992`, b8 `0.995`, b5.3 `0.981`, b10.3 `0.984`.
- `associations.json`: P20 harmonic `R²` vs `r` has Spearman `ρ=0.912`; vs `E_total`
  `ρ=-0.886`. Ring distortion is therefore strongly associated with failure, not
  coexisting with a well-ordered ring.
- What *does* coexist with failure is high PCA capacity and held-out decodability:
  P20 PCA4 `R²` is `0.999` at b5, `0.969` at b7, `0.942` at b15; direct linear target
  `R²` is `0.695` at b5, `0.821` at b7, `0.646` at b15.

**Why it matters.** This is the largest scientific mismatch in the current README. It
turns the geometry story upside down: ring geometry is predictive of failure, while
capacity/decodability is the thing that survives. The paper's real claim is the
dissociation between **decodability** and **forecast use**, not between ring geometry
and failure.

**Proposed fix.**

- Abstract: “Held-out decoding shows that useful predictive statistics remain accessible
  even at failing bands; the harmonic ring itself is distorted.”
- Sec 2 core conclusion: replace “well-ordered ring geometry” with “high PCA capacity and
  strong held-out decodability, despite distorted harmonic rings.”
- Add one sentence with the ring `R²` values and `ρ=0.912` (or put it in the appendix).

**Acceptance check.** No sentence in README/PLAN/group READMEs asserts a well-ordered
ring at a band with `r<0.5`; the replacement sentence is consistent with
`geometry.json`, `capacity.json`, `decoding.json`, and `associations.json`.

---

### R-02 — P0 — “not explained by integer/fractional or frequency” is too strong

**Locations:** [README.md:86](../README.md#L86);
[experiments/0_failure/README.md:5-6](../experiments/0_failure/README.md#L5-L6).

**Claim as written:**

> The failure is structured but is **not explained by** an integer/fractional or
> high-/low-frequency dichotomy.

**Evidence:**

- Fractional bands: `93/126` pass `r≥0.5`; integer bands: `6/15` pass. Two-sided Fisher
  exact `p=0.0137`.
- Spearman between band and `r`: `ρ=-0.546`; between band and `Δk`: `ρ=+0.568`.
- Binned median `r`: `1≤b<3` `0.989`; `3≤b<5` `0.834`; `5≤b<7` `0.723`;
  `7≤b<9` `0.711`; `9≤b<11` `0.628`; `11≤b<13` `0.523`; `b≥13` `0.324`.

There is a clear association with both band type and frequency; it is simply not
deterministic. Exceptions such as b5 vs b5.3 and b7 vs b8 are real, but “not explained”
overstates them.

**Why it matters.** A reviewer can reproduce the Fisher test and the frequency trend in
minutes. The current wording invites the objection that the paper is ignoring its own
strongest predictor.

**Proposed fix.** Use:

> Failure is associated with both integer/fractional band type and frequency, but
> neither is deterministic: 93/126 fractional bands pass `r≥0.5` vs 6/15 integer bands
> (Fisher p=0.0137), and retention declines with band (Spearman ρ=−0.55), with
> exceptions such as b5 vs b5.3 and b7 vs b8.

Add the Fisher/Spearman numbers to the main text or appendix.

**Acceptance check.** The sentence no longer says “not explained”; the abstract's
“neither integer nor fractional bands form a uniformly failing or succeeding class” is
kept (it is true) and the two are consistent.

---

### R-03 — P0 — `docs/README.md` still asserts the superseded story

**Locations:** [docs/README.md:19-27](../docs/README.md#L19-L27),
[docs/README.md:306-325](../docs/README.md#L306-L325),
[docs/README.md:339-355](../docs/README.md#L339-L355).

**Claim as written:** the positioning document still says the band-matched residual
linearization is rank 2, b4 has 52% ring energy, the E3/E8/E10 probes are current, and
the contribution includes a rank-2 readout.

**Evidence:** the current README says the opposite in
[README.md:164-174](../README.md#L164-L174): no `G_b`, `R_b`, Jacobian, or
information-sufficiency claim; `readout.py`, `rb_audit.py`, and `gb_calibration.py` are
archived and not Sec 3 evidence. The new `PLAN.md` follows the new scope.

**Why it matters.** `docs/README.md` is the single related-work/positioning document. A
reviewer or collaborator reading it will get a different paper from the one the README
describes.

**Proposed fix.** Either:

1. Add a prominent header at the top: “Pre-consolidation; kept for related-work
   positioning. Current claims are in README.md and PLAN.md.” Mark §0, §3, §6, §7 as
   historical; or
2. Rewrite §0/§6/§7 to the new scope and drop the `R_b`/rank-2/E10 audit.

Keep the related-work sections and references; they are still useful.

**Acceptance check.** No current-facing section of `docs/README.md` asserts `R_b`, rank-2
readout, 52% ring energy, or E10 as current evidence.

---

### R-04 — P1 — the quadratic probe is worse at all nine bands, not just “not uniformly better”

**Locations:** [README.md:128-131](../README.md#L128-L131);
[experiments/1_representation/README.md:27-30](../experiments/1_representation/README.md#L27-L30).

**Claim as written:** “PCA-16 quadratic probing is not uniformly better.”

**Evidence:** target quadratic `R²` is lower than linear at **all nine** bands:

| band | linear | quadratic |
|---|---:|---:|
| 4 | 0.925 | 0.817 |
| 5 | 0.695 | -1.650 |
| 5.3 | 0.692 | 0.655 |
| 6 | 0.723 | -3.759 |
| 7 | 0.821 | -0.809 |
| 8 | 0.953 | 0.857 |
| 10 | 0.602 | 0.420 |
| 10.3 | 0.763 | 0.514 |
| 15 | 0.646 | -6.461 |

The largest-magnitude quadratic-target shuffle is `-0.4145` (b15), so the probe is unstable as
well as worse. The synthetic test in `tests/test_probe_fold.py` shows the method *can*
recover a product feature; the real result is a capacity/regularization limitation, not
evidence that nonlinear information is absent.

**Comparison caveat.** The linear baseline in `decoding.py` uses the full 1280-d state
(`pca_k=None`), while the quadratic probe uses 16 PCA coordinates. The two are not
nested: the quadratic model has only 16 linear directions plus 136 degree-2 products,
whereas the linear model has all 1280 directions. A matched PCA-16 linear baseline is
missing, so “quadratic is worse at all nine” may reflect the PCA bottleneck rather than
absence of nonlinear information. The synthetic test in `tests/test_probe_fold.py` uses
`pca_k=4` for both probes, which is why it is a fair nested comparison; the real
decoding run is not.

**Why it matters.** “Not uniformly better” implies “sometimes better”; it never is. A
reviewer could read the current sentence as a claim of nonlinear recovery; the data do
not support that. Without a matched PCA-16 linear baseline, the quadratic result cannot
separate “nonlinear information is absent” from “16 PCs are too few.”

**Proposed fix.** Say:

> The PCA-16 quadratic probe was worse than the full-state linear baseline at all nine
> bands (four held-out `R²` values are negative), and its shuffle can be as low as −0.41.
> The two probes are not nested (16 PCs vs 1280-d linear), so we do not use this as a
> nonlinear-recovery test; the synthetic control shows the method works when the product
> feature is present.

If a nonlinear-recovery claim is important, first add a matched PCA-16 linear baseline,
then replace PCA-16 quadratic with a fair kernel/RFF probe or a small MLP; otherwise drop
the quadratic column or keep it as a negative control.

**Acceptance check.** No sentence implies quadratic “sometimes helps”; the text states
all-nine-worse than the full-state linear baseline and the shuffle caveat; the paper does
not claim nonlinear absence.

---

### R-05 — P1 — token-difference claim misses the strong band-specific result

**Locations:** [README.md:130](../README.md#L130);
[experiments/1_representation/scripts/plot.py:145-181](../experiments/1_representation/scripts/plot.py#L145-L181)
and the token-difference panel in
[`decoding.png`](../experiments/1_representation/figs/decoding.png).

**Claim as written:** “Token differences do not consistently improve advance decoding.”

**Evidence:**

- `p20_diff` **linear** is negative at all nine bands (`-0.120` to `-0.151`).
- `p20_diff` **quadratic** is positive at 8/9 bands (`0.401`–`0.887`); it is higher than the
  `p20` quadratic score at five bands (b5, b6, b7, b10, b15).
- `p0_diff` **quadratic** reaches `0.999` at b5.3 and b10.3 (shuffle `-0.046` and
  `-0.043`).

The statement is technically true, but it hides the 0.999 result and the positive
quadratic differences. The figure includes a token-difference panel with orange
quadratic bars; the legend labels the open circles “p0 quadratic,” but that panel uses
`p0_diff`, not `p0`.

**Why it matters.** The figure and text currently point in different directions. A
reviewer will ask why the 0.999 is not discussed.

**Proposed fix.** Either:

- Report the full result in one sentence: linear token differences never improve;
  quadratic token differences are positive at eight bands and beat p20 quadratic at five, with `p0_diff` quadratic at 0.999 for
  b5.3/b10.3; treat this as a band-specific nonlinear code, not a consistent improvement;
  or
- Drop the token-difference panel and the claim.

Fix the legend to say “p0/p0_diff quadratic (panel-dependent)” or label each panel
separately.

**Acceptance check.** The text and figure agree; the legend matches the array used in
each panel; the 0.999 is either reported or the panel is removed.

---

### R-06 — P1 — the frequency leave-one-band-out result is negative and should be stated plainly

**Locations:** [README.md:133-137](../README.md#L133-L137);
[experiments/1_representation/README.md:41-42](../experiments/1_representation/README.md#L41-L42).

**Claim as written:** “this separate split does not erase shared held-out-phase
decodability.”

**Evidence:** frequency held-out-phase `R²` is `0.615` (p0) and `0.537` (P20);
leave-one-band-out is `0.341` (p0) and **`0.024`** (P20). P20's frequency code does not
transfer across bands. The p0 tokenizer retains some band information (`0.341`); P20
does not.

**Why it matters.** The current sentence is defensive spin. The negative result is
actually useful: it supports the view that the P20 frequency code is band-specific.

**Proposed fix.** State:

> Within-band held-out-phase decoding is 0.615 (p0) / 0.537 (P20), but P20 frequency
> decoding does not transfer across bands (leave-one-band-out R²=0.024; p0=0.341).

Then use it as evidence for band-specificity, not as a caveat to be minimized.

**Acceptance check.** The negative LOBO result is explicit; no “does not erase” wording.

---

### R-07 — P1 — `E_aniso` is a residual, not an energy; it can be negative

**Locations:** [README.md:146](../README.md#L146);
[experiments/2_residual/README.md:20](../experiments/2_residual/README.md#L20);
the “Anisotropy” legend in
[`natural_residuals.png`](../experiments/2_residual/figs/natural_residuals.png).

**Claim as written:** “explicit fractional-band anisotropy” / “fractional-band
anisotropy is explicit.”

**Evidence:** `E_aniso = E_in - E_gain - E_phase`. Natural `E_aniso` is numerically zero
for integer bands and up to `3.8e-5` for fractional bands; in the advance pass it ranges
from `-0.00326` to `0.00935`. It is a residual term, not a non-negative energy.

**Why it matters.** Calling a negative number an energy is a reviewer trap. The
decomposition is still exact; only the label is wrong.

**Proposed fix.** Define it as “the in-band residual after gain and phase (can be
negative)” and add a footnote to the table/figure. Do not call it an energy; keep the
“anisotropy” label only if it is explicitly defined as the residual.

**Acceptance check.** Definition, table header, and figure legend agree; the paper does
not present `E_aniso` as a physical energy.

---

### R-08 — P1 — b5/b7 are illustrative, but most failures are gain-dominant

**Locations:** [README.md:20](../README.md#L20),
[README.md:152-154](../README.md#L152-L154);
[experiments/2_residual/README.md:5-6](../experiments/2_residual/README.md#L5-L6).

**Claim as written:** “The dominant component differs across failures: b5 is
phase-dominant, whereas b7 is gain-dominant.”

**Evidence:** over the 19 natural bands:

- phase-dominant: b5, b13 (b9 is essentially tied; b6.5 is phase-dominant but r=0.440);
- gain-dominant: b6, b7, b10, b11, b14, b15.

So most failing bands are gain-dominant; b5 is the clear phase-dominant example, b13 is
a second. The claim “differs” is true, but the two examples are not a balanced taxonomy.

**Why it matters.** A reader may infer that phase and gain failures are equally common.
The 19-band figure already shows the truth; the text should say it.

**Proposed fix.** Add one sentence: “Most failing bands are gain-dominant (b6, b7, b10,
b11, b14, b15); b5 and b13 are phase-dominant; b9 is near-tied.” Keep b5/b7 as canonical
examples, label them as illustrative.

**Acceptance check.** The text does not imply a balanced split; the 19-band figure and
the sentence agree.

---

### R-09 — P1 — the `1_representation` figures are stale and one annotation does not match the JSON

**Locations:**
[`geometry.png`](../experiments/1_representation/figs/geometry.png),
[`capacity.png`](../experiments/1_representation/figs/capacity.png),
[`decoding.png`](../experiments/1_representation/figs/decoding.png);
[plot.py](../experiments/1_representation/scripts/plot.py);
[decoding.json](../experiments/1_representation/outputs/decoding.json).

**Evidence:**

- Figure mtimes are `2026-11-05 15:37`; `plot.py` is `16:34`; `decoding.json` is
  `09:33`. The figures predate the final plotting code.
- The `decoding.png` “Advance Δ: last token” panel annotates the b5.3 p0 quadratic value
  as `-3.4`; the current `decoding.json` has `delta -> p0 -> quadratic` at **`-8.053`**
  (`-3.45` is the *target* family value). This is direct evidence that the figure was
  generated from an older JSON or an older plotting path.
- The token-difference panel uses `p0_diff` but the shared legend says “p0 quadratic.”
- `capacity.png` annotates b10/b15 only; the README narrative highlights b5/b7.

**Why it matters.** The paper's Fig 2/3 are not the final artifacts. The paper would be
submitted with figures that do not match the JSON.

**Proposed fix.**

1. Run `make -C experiments/1_representation` and inspect the three PNGs.
2. Fix the p0 vs p0_diff legend (panel-specific labels).
3. Annotate b5 and b7 in the capacity scatter.
4. Fix the `advance_residuals.png` copy-total caption (see R-18) while rerunning.

**Acceptance check.** Figure mtimes are later than `plot.py` and `decoding.json`; the
b5.3 p0 annotation matches the JSON; legends match the arrays; the paper figures are the
regenerated files.

---

### R-10 — P1 — the “59/141” count is threshold-dependent

**Locations:** [README.md:15](../README.md#L15) and
[README.md:66-70](../README.md#L66-L70),
[experiments/0_failure/README.md:7-9](../experiments/0_failure/README.md#L7-L9).

**Claim as written:** “only 59/141 bands jointly pass descriptive retention and
phasor-error cuts.”

**Evidence:** at `r≥0.5`:

| `Δk` cut | joint passes |
|---|---:|
| ≤0.1 | 36 |
| ≤0.2 | 59 |
| ≤0.3 | 87 |

At `r≥0.8` and `Δk≤0.2`: 52. The count is real at the stated cuts, but it is not a
robust property of the sweep.

**Why it matters.** “Only 59” is rhetorically strong but easy to challenge by moving one
threshold. A sensitivity table makes the claim honest and still supports “broad but
incomplete.”

**Proposed fix.** Add a small sensitivity table (or a footnote) and phrase the abstract
as “at the pre-registered descriptive cuts” if the cuts are indeed pre-registered;
otherwise say “at these descriptive cuts.”

**Acceptance check.** The paper reports at least two threshold combinations; the word
“only” is qualified.

---

## P2 — reproducibility, docs, and smaller inconsistencies

| ID | Location | Issue | Proposed fix |
|---|---|---|---|
| R-11 | [AnonymousSubmission2027.tex](../docs/paper/AnonymousSubmission2027.tex) | Still the AAAI template; no paper draft. | Write the 4-page draft or mark the file as a placeholder. |
| R-12 | [README.md:221-229](../README.md#L221-L229); [PLAN.md:160](PLAN.md#L160) | Reproduce path omits `3_appendix`; PLAN says “all three” while README says four groups. | Add `make -C experiments/3_appendix` or state the appendix is frozen; reconcile the count. |
| R-13 | [README.md:72-79](../README.md#L72-L79); [README.md:152-157](../README.md#L152-L157) | Sec 1 uses 16 phases; Sec 3 natural uses 32; b5 total is 2.070244 vs 2.069902. | Footnote the phase count; explain the first-16 consistency check. |
| R-14 | `census.json` | Cross-model census is 19 bands, not 141; the abstract says “cross-model census.” | State the 19-band grid in the appendix/table. |
| R-15 | [experiments/3_appendix/README.md:13](../experiments/3_appendix/README.md#L13) | Calls `dft.py` a “fixed DFT analysis/synthesis model”; the code is a learned `DFTTransformer`. | Use “DFT-feature transformer” or describe the fixed mixing + learned readout. |
| R-16 | [README.md:104](../README.md#L104) | “per-patch revin” is actually the deployed running-stat revin in `decode` (cumulative over patches 0..i). | Say “deployed revin path” or “running per-patch stats.” |
| R-17 | [probe.py](../src/gap/probe.py) `cv_probe` | PCA/scaling are fit on the outer training fold; the inner CV only selects alpha, so it is not fully nested. | State the caveat, or refit PCA/scaling inside each inner fold. |
| R-18 | [`advance_residuals.png`](../experiments/2_residual/figs/advance_residuals.png) | Copy-total and copy-phase curves are visually indistinguishable; caption says “distinct.” | Plot the difference or soften the caption. |
| R-19 | `decoding.json`, `capacity.json` | Generated before the 16:59 `probe.py` refactor; the refactor is behavior-preserving, but the artifacts are older than the final code. | Rerun `make -C experiments/1_representation`; record the new mtimes. |
| R-20 | [README.md:125-137](../README.md#L125-L137); [1_representation/README.md:32-39](../experiments/1_representation/README.md#L32-L39) | Tables show 6 canonical bands; the text says “across the nine bands.” | Add “selected six; full nine in JSON” or show all nine. |

## Recommended order

1. **P0 text fixes** — R-01, R-02; decide R-03 (archive vs rewrite docs/README).
2. **P1 framing** — R-04 through R-08; add R-10 sensitivity table.
3. **P1 figures** — R-09: rerun `1_representation`, fix legends/annotations, inspect.
4. **P2 hygiene** — R-12 through R-20; rerun the relevant Makefiles.
5. **Paper draft (R-11)** — use the corrected, narrower claims.

## Open decisions

1. **R-01:** confirm the replacement claim: “distorted rings + high capacity/decodability”
   rather than “well-ordered ring geometry.”
2. **R-02:** confirm “associated but not deterministic” and whether the Fisher/Spearman
   numbers go in the main text or appendix.
3. **R-04:** keep the quadratic probe as a negative control, replace it with a fair
   nonlinear probe, or drop it.
4. **R-05:** keep the token-difference panel and report the 0.999, or remove the panel.
5. **R-03:** archive `docs/README.md` with a header, or rewrite §0/§6/§7.
6. **R-09/R-19:** rerun all figures (at least `1_representation`) and `3_appendix`
   before writing, or freeze the appendix artifacts explicitly.
