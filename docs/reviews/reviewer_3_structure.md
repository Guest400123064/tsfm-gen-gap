# Reviewer 3 — Structure and chain-of-thought completeness

**Target**: `tsfm-event-horizon/README.md`, "The Patch Grid Is Not Neutral" (AI4TS @ AAAI-27, 4–7 pp).
**Evidence base**: `tsfm-freq-bias/experiments/README.md`. The load-bearing entries are the pretrained
`P16*` series (`2026-10-08` … `2026-10-12`, lines ~2752–3299): `P16`, `P16b`–`P16s`. The synthetic
programme (`P0`–`P17`, `T1`–`T5`, `O1`, `G1`–`G4`) is used only for context; it is a *different*
(share/predictability) axis and the paper must not merge the two.

Scope of this review is logic only: claim→evidence traceability, chain completeness, unresolved
internal tensions, and the consequences for a 4–7 page layout. Taste, presentation and writing are
out of scope.

---

## 1. Claim → evidence map

Status legend: **Direct** = a logged experiment measures the claim; **Inference** = a defensible
reading of direct evidence plus an argument/model; **Asserted** = no experiment measures it;
**Contradicted** = the log contains a datum that contradicts the claim as written.

| # | Claim in README | Evidence in journal | Status |
|---|---|---|---|
| C1 | Smooth on the continuum, catastrophic failure on a lattice aligned with the model's own patch grid | `P16` (2026-10-08) retention table `r(b)`; `P16d` dense sweep, two models | **Direct** (TimesFM + Bolt) |
| C2 | Failure is a *pole*, not gradual degradation; "razor-thin nulls" | `P16d` b=6: 0.0058 at 6.0 vs 0.75 at 5.9; `P16c` integer-pinned, half-width ±0.03 band | **Direct** (width is finite, not zero — see §3.6) |
| C3 | "Invisible to random sampling and therefore to every aggregate benchmark" | none | **Asserted** (extrapolation from the measure-zero argument) |
| C4 | Surviving set = patch divisors: TimesFM {1,2,4,8}, Bolt {2,4,8}, "drops 1" | `P16d` (TimesFM dyadic-32, Bolt dyadic-16); `P16b` correction | **Direct**, but the dichotomy is incomplete — partials exist (`P16c` b=3 0.76, b=12 0.61; `P16o` Bolt b=6 partial) |
| C5 | Persistence beats a ~200M-param model on the failing set | `P16`: "persistence beats the 231.3M-parameter model" | **Direct** (README says 200M; log says 231.3M) |
| C6 | Failure is misrouting, not blanking: b=5 locks to 5.33+4.58, b=6 bistable | `P16g` (b=5 55% energy at ≈5.5; b=6 34% relocated), `P16h` E3 (b=5 5.33+4.578; b=6 branches 5.287 vs 6.436) | **Direct for TimesFM**; `P16o` shows Bolt *drops* instead — see §2 Gap 2 |
| C7 | Mixtures fail nonlinearly; **any** null-band power drags trained bands, graded by share (25%→96%, 50%→32%) | `P16m` (interference exists), `P16n` dose arm (0.25/0.5/0.75 → 0.957/0.323/0.056) | **Dose part Direct; "any" part Contradicted** — `P16n` band 6 *raises* host 4 to 1.22; `P16o` Bolt 5/7 *enhance* 1.13–1.49 |
| C8 | Bands are "orthogonal in function space and patch-local" | synthetic `P2b`/`P13`; `P16k` synthesis directions | **Inference** (no orthogonality measurement in the pretrained setting) |
| C9 | Failing set is measure-zero; benchmarks hit it with probability zero | integer-period construction argument (`P16c`) | **Asserted** (no benchmark experiment) |
| C10 (link 1) | Degenerate slice: integer cycles/patch ⇒ every patch bit-identical ⇒ context carries no drift | `P16b`, `P16h` (16 tokens pairwise cos 1.000000), `P16j` | **Direct** |
| C11 (link 2) | Sparse support: training touches the slice only at {1,2,4,8}+const; everything else zero loss share | `P16c` reading of TimesFM's synthetic generator (§A.8, integer periods) + observed retained set | **Asserted/inferential** — the pretrained loss share on the slice was never measured; controlled SimTFM is roadmap |
| C12 (link 3) | Position invariance → 20-block stack collapses to a single-patch function | `P16j`: h(0)=h(15) bit-identical every layer; architecture argument (RoPE q/k only, count-invariant attention) | **Direct** for invariance; the reduction to a single-patch function is architecture-proved, spot-checked at 2 positions / 6 bands |
| C13 (link 4) | Tone info survives to the last block; failure is directional; block-20 state ~90° from every trained tone direction; head synthesis ~orthogonal | `P16e` (layer-wise R²≈1, no cliff), `P16f` (cos(∇E₆,d)=0.012 vs 0.763), `P16k` (cos(h5,h4.8)=−0.049; Gram–Schmidt residual 0.943) | **Direct**, but the "~90° from *every* trained tone" is mis-stated — see §3.4 |
| C14 (link 5) | Mostly content-blind proportional carrier tax (~45% FFN, ~14% attention); shallow→flipped, deep→stay; boundary **geometric**, not a trained classifier | `P16r` (FFN −0.38…−0.47, attention −0.14, "mostly content-blind"), `P16p` (graded sigmoid, C not B), `P16q` (PC1 94.5%) | **Tax magnitude Direct; "shallow/deep" Contradicted by noise; "not a classifier" Asserted** |
| C15 (link 6) | Carrier *existence* init-generic; *dominance* (94% PC1) and routing trained; training = "one large rescale of a generic axis + thin carving" | `P16s` (untrained PC1 0.19–0.36 vs trained 0.93–0.95; routing entirely trained), `P16q` (94.5%) | **Dominance/routing Direct; "rescale of a generic axis" Contradicted** — `P16s`: the untrained dominant direction is *orthogonal* to the trained carrier (\|cos\|≤0.047); `P16s` calls the carving "bigger than expected" |
| C16 | Public weak-spot recipe: singular set = periods dividing the patch; survivor set = training support, "readable from the model paper" | `P16c` §A.8 reading; `P16d` | **Inference** (validated on one model's appendix; `P16c` notes Chronos's KernelSynth uses a *different* set) |
| C17 | Benchmark blindness; measure coverage on the discretization lattice | none | **Asserted** |
| C18 | Worked example of representation-geometry analysis for TSFMs | `P16e`–`P16k`, `P16r`, `P16s` | **Direct** — the genuine methodological contribution |

**Reading of the map.** C1–C2, C5, C6 (TimesFM), C10, C12, C13 and C18 are well supported and
reproducible. The interpretive layer — C3, C7 ("any"), C8, C9, C11, C14 (geometric boundary), C15
(rescale framing), C16–C17 — is where the paper's language outruns the experiments. Three of those
(C7, C14, C15) are not merely unsupported but *contradicted* by logged data.

---

## 2. Top logical gaps / leaps, ranked

### Gap 1 (critical) — "the boundary is geometric, not a trained classifier" (link 5 → punchline)
The chain wants: a mostly content-blind, proportional carrier tax + upstream placement ⇒ an apparent
boundary that is *geometry*, i.e. no trained decision. The tax magnitude is well measured (`P16r`),
but the *keep-vs-collapse decision* is never shown to be tax-only:
- `P16q`: white noise has carrier-cos 19 = **+0.907**, *above* the working tones' 0.703, yet `Δcos =
  −0.59` (working-like collapse). So the response is **not** a function of carrier depth — the
  monotone "shallow→flipped, deep→stay" story fails on the noise control.
- `P16q`: the informative discriminator "lives in the out-of-plane geometry (PC2 carries only 1.4 %)"
  and "the 'why block 20 keeps the carrier for nulls but collapses it for noise' is the open
  question."
- `P16r`: the tax itself *is* content-sensitive ("noise is taxed harder −0.60 vs −0.45").
- `P16p`: block 20 is "not scale-equivariant" and its response depends on carrier-cos **and norm**
  (ρ +0.978 with ‖h19‖ vs +0.725 with cos19).

The leap is from "we decomposed the response into a shared-direction component plus a residual" to
"there is no trained classifier." That is an unsupported (and currently unfalsifiable) negative, and
it is the paper's mechanistic headline. **Fix**: claim only that a mostly content-blind tax accounts
for the *graded* part of the routing; state explicitly that the binary keep/collapse decision is an
unexplained trained feature of block 20 living in a ~1.4%-variance subspace. Reviewers who read
`P16q` will otherwise conclude the mechanism section over-claims.

### Gap 2 (major) — the chain is a TimesFM account presented as the account of the pole
Steps 4–5 of the chain (directional mismatch → misrouting → carrier tax) are TimesFM-specific.
`P16o` (Bolt, patch 16) reports the *same* singularity and interference but a different readout:
Bolt **drops the null component's power wholesale** (total power 0.25–0.56 vs TimesFM's misrouted
~half) and its carrier is weaker (PC1 0.614 vs 0.896). Within TimesFM the null class is itself
heterogeneous (`P16q`: {5},{6},{7} have ‖Δcos‖≤0.05 but {10} responds "like neither", cos20→0.68).
So "the failure is a misrouting" is one model's mechanism, not the mechanism of the phenomenon. The
README presents the chain as the mechanism *of the phenomenon* (which is correctly cross-model in
C1–C2). **Fix**: split the chain into (i) the cross-model phenomenon and (ii) the TimesFM readout
mechanism, and say plainly that Bolt's readout implements the same singular set with a drop rather
than a misroute.

### Gap 3 (major) — link 2 (zero loss share on the slice) is asserted, not measured
`C11` is the causal heart of "untrained slice": if training loss has zero share on non-divisor
degenerate bands, the model's behaviour there is arbitrary. The only support is a *reading* of
TimesFM 2.5's synthetic generator (integer periods, §A.8) plus the observed retained set {1,2,4,8}.
For the pretrained model the loss share on the degenerate slice was never measured — the controlled
SimTFM experiment ("train on integer-period tones, predict {1,2,4,8} survive, {5,6,7} die") is still
a roadmap item. Until it runs, link 2 is a hypothesis, and the paper should label it as one and state
the decisive experiment.

### Gap 4 (major) — "one large rescale of a generic axis" contradicts its own orthogonality datum
`C15`. `P16s` says untrained nets have a shared drift direction but "the direction is seed-specific
and **orthogonal** to the trained carrier (\|cos(n̂_tr, n̂′)\| ≤ 0.047)." If the trained carrier is
orthogonal to each init-generic direction, training did not *rescale* that axis; it created a new
dominant direction (or the "rock" is a different object — a shared drift that training rotates away
from). The rock/carving metaphor, and the word "rescale", must be re-derived from what `P16s`
actually shows: a generic *tendency* exists, and the trained carrier is a distinct trained axis.

### Gap 5 (moderate) — "position invariance ⇒ single-patch function"
`C12` is nearly sound: `P16j` proves bit-identical h(0)/h(15) at every layer and the architecture
argument (RoPE on q/k only; count-invariant attention over identical values) proves the general case.
Two caveats the paper must state rather than hide: (a) the empirical base is 2 of 16 positions and 6
bands — the general statement is architecture-proved and spot-checked; (b) `P16j`'s own 5.3 contrast
(rel.diff 1.819, cos flipping +0.65→−0.65) shows position dynamics are fully alive for
non-degenerate content, so "position invariance" is a property *only* of the degenerate slice and is
trivially implied by identical patches. It should be presented as the *interface consequence* (the
stack reduces to a map of one patch), not as a discovery.

### Gap 6 (moderate) — "measure-zero" / "every aggregate benchmark" rhetoric
`C3`, `C9`. The measure-zero statement is true in the space of *frequency values* under continuous
random sampling, but (a) the nulls have finite width (0.02–0.08 band units; `P16h`), (b) partials
exist ({3,12} TimesFM, {6,12} Bolt), and (c) training generators and real benchmarks can draw
integer-period signals, i.e. they can *land on* the lattice deliberately. "Invisible to every
aggregate benchmark" is a conjecture about benchmark composition, not a result. **Fix**: state it as
"Lebesgue-measure-zero in input frequency but of finite width, and reachable by any generator that
draws integer periods," and mark benchmark blindness as a proposal to be tested (`C17`).

### Gap 7 (minor) — the weak-spot recipe is validated on one appendix
`C16`: "readable from the training-data section of the model's paper" is supported for TimesFM's
synthetic seasonal generator; `P16c` itself notes Chronos's KernelSynth uses a different discrete set.
The recipe is promising and testable, not yet established across models. One sentence of calibration.

---

## 3. Internal tensions that must be addressed

These are places where two logged entries, or a README sentence and its own evidence, disagree. A
workshop reviewer who checks the numbers will find them; better to own them.

**T1. The noise anomaly breaks the carrier-cos monotonicity.** `P16q`: white noise at cos19 +0.907
(above working tones 0.703) collapses like a working tone (Δcos −0.59); const has the smallest norm
(17.6) and the largest drop (−0.817). The README's link 5 sentence — "trained tones arrive shallow in
the carrier and get flipped out; nulls arrive deep and stay" — is falsified by its own control. The
paper must either report the noise/const controls (and say the discriminator is not carrier depth) or
drop the monotone-depth sentence.

**T2. Mixture interference is non-monotone / partner-specific.** README: "**any** null-band power
drags the trained bands down, graded by the null's share." Evidence: `P16n` "**6 RAISES host 4 to
1.22**"; grading "correlates better with the partner's own S128 (ρ 0.88 for host 8, 0.41 for host 4)"
than with null depth; `P16o` Bolt "5/7 **ENHANCE** the host (1.13–1.49)", "6 drags neither
(0.97/1.29)". The dose arm (`P16n` 0.25/0.5/0.75 → 0.957/0.323/0.056) *is* monotone, so the graded
claim survives for *share within one mixture*, but not for "any null band." Both facts must appear.

**T3. Rock vs carving, and "thin" carving.** `P16s` says the carving is "bigger than expected": it
includes (a) amplification of a shared direction to dominance (0.3→0.94 share), (b) class-dependent
norm dynamics at blocks 17–19, (c) the entire block-20 tax and routing, (d) the beyond-PC1 texture
(S_b/S_w 0.961 vs 0.28–0.32 untrained). "One large rescale … plus a **thin** content-specific
carving" undersells (b)–(d). This compounds Gap 4 and should be rewritten in `P16s`'s own terms.

**T4. Two different objects are both called "the carrier."** README link 4: "the block-20 state
points along a shared 'carrier' direction **~90° from every trained tone direction**." But `P16k`'s
~90° figure is h5 vs its phase-matched flank (cos(h5,h4.8) = −0.049); the *carrier* in `P16n`/`P16q`
is the **generic** mid-stack direction that working tones also align with (cos ≈ 0.70–0.85 per
`P16n`; cos19 0.703 for working tones and +0.975 between PC1 and the null direction per `P16q`). The
carrier is roughly 45°, not 90°, from working tones. The "null direction" (h5/h6 shared, cos +0.835,
"~70° from every working tone") is a *different* object from the mid-stack PC1 carrier. The paper must
name three things distinctly: the mid-stack carrier (PC1), the null direction (n̂), and the band-20
readout mismatch angle. As written, link 4 contains a numeric error.

**T5. Bolt's b=6 partial and the missing third class.** `P16o`: b=6 is a **PARTIAL** null for Bolt
(S 0.14, like b=12), and TimesFM has partials b=3 (0.76) and b=12 (0.61). A pole/survivor dichotomy
cannot represent "partial." Also README's "Bolt … drops 1" misreads `P16d`: Bolt's b=1 reads 0.83 as
its *low-pass floor*, not a spike — Bolt does not "drop" band 1 any more than it drops every
non-spike band. Use a three-class taxonomy (survivor / partial / null) and describe Bolt's floor
correctly.

**T6. A 94%-one-dimensional geometry that hides its own mechanism.** `P16q`: PC1 = 94.5% of block-19
energy, cos(PC1,n̂)=+0.975; PC2 = 1.4%. The routing discriminator is stated to live in that 1.4%
(`P16q`), and the untrained-vs-trained contrast is 0.19–0.36 → 0.93–0.95 (`P16s`). There is a real
tension: if the *decision* lives in the 1.4% out-of-plane residual, then the "carrier tax along PC1"
cannot be the decision mechanism — it is a large shared rescaling that is mostly orthogonal to what
actually separates classes. The paper must say which quantity carries the decision and stop implying
the tax does. This is the same fault line as Gap 1.

**T7. The pretrained pole is a different axis from the parent project's frequency-bias law.**
`P16b` explicitly frames grid alignment as "a **third axis** … present in neither the power-share nor
the predictability account." The synthetic programme (`P13`, `P14`, `P15`, `P8`, `T5`) establishes
`r = G(loss-share)` and position/dimension invariance (`P16`/`P17` of the *synthetic* series). The
pretrained failure is **not** a share effect: b=8 has a tiny band share yet is retained perfectly,
while b=5/6 (similar low-power regions) are annihilated. If the paper imports "the patch grid is not
neutral" language from the frequency-bias programme without this separation, it will look as though
it is re-deriving the share law. Keep the two axes explicitly disjoint.

*Housekeeping (not logic, but it will bite the camera-ready):* two different experiment series are
both named `P16` — the synthetic carrier-invariance run (2026-09-19) and the pretrained
phenomenology series (2026-10-08 onward). Any figure/experiment numbering in the paper must
disambiguate them. Likewise the README says "200M-parameter"; the checkpoint is 231.3M.

---

## 4. Recommended section-by-section revision plan (4–7 pages)

**One figure carries the most weight**: the dense frequency sweep `r(b)` for TimesFM (patch 32) and
Chronos-Bolt (patch 16), with each model's own lattice marked and the null/partial/survivor classes
shaded (`P16d` + `P16`). It is the paper's entire thesis in one panel — the lattice alignment, the
razor thinness, the cross-model patch-following, and the contrast with the smooth background. Give it
the space; everything else in §2 can be a table row. The runner-up is the block-20 mechanism panel:
the carrier-tax decomposition (`P16r`) beside the readout-direction mismatch (`P16k`/`P16f`). If the
page budget permits only two figures, these are the two. Cut all other figures to the appendix.

**§1 Introduction (0.75–1 p).** Keep the claim and the "smooth continuum, poles on the lattice"
reframing, compressed to one paragraph. State the three contributions in falsifiable terms:
(1) the phenomenon (cross-model, persistence-beating), (2) the readout-side mechanism (TimesFM), (3)
the init-generic seed vs trained amplification. Add the three-class taxonomy sentence and the
measure-zero *with finite width* caveat up front — it pre-empts the strongest reviewer objection.

**§2 The phenomenon (1.5 p).** Headline table (the README's five bands — good) + the money figure.
Keep: razor-thin nulls; the surviving set = patch divisors; Bolt cross-check; the mixture
dose-response; the persistence baseline as a first-class number. **Add** a one-paragraph honest
report of the non-monotonicity (T2: band 6 raising host 4, Bolt enhancements) and of the partials
(T5). **Cut** the full 15-band mixture grid and Bolt's full scan to the appendix. Keep the
"misrouting vs drop" contrast as one sentence, flagged as model-specific (Gap 2).

**§3 The mechanism (1.5–2 p).** This is where the calibration matters most. Present the chain in
three admissions rather than five flat assertions:
1. *Degenerate slice + position invariance* (links 1 and 3 merged): identical patches ⇒ bit-identical
   token states ⇒ the stack is a single-patch function. One figure or half a figure; cite `P16b`,
   `P16h`, `P16j`; state the architecture proof.
2. *Readout-side survival and directional mismatch* (link 4): layer-wise R²≈1, no cliff; the state
   direction is misaligned with the band's synthesis direction; component-feeding reproduces the
   misrouted lobes. Report the *correct* geometry per T4 (name carrier, null direction, and mismatch
   angle separately; fix the "~90°" sentence).
3. *The tax* (link 5): report the ~45%/−14% decomposition, then **immediately** the two controls that
   qualify it — noise at cos19 0.907 collapsing (T1) and the response depending on norm as well as
   direction (`P16p`). Demote "geometric, not a trained classifier" to "a mostly content-blind tax
   explains the graded part; the keep/collapse discriminator is an unexplained out-of-plane feature."
   This is the single most important rewrite in the paper.

**§4 The origin (0.5 p).** Keep the endpoint comparison and the honest framing. State `P16s` cleanly:
existence and monotone norm growth are generic; dominance, the class-dependent norm dynamics, the
block-20 routing and the beyond-PC1 texture are trained. **Drop "rescale of a generic axis"** or
explain the orthogonality (Gap 4 / T3). Explicitly note this is a re-initialisation endpoint
comparison (4 schemes), not a training-dynamics curve — the roadmap's SimTFM run is what would close
it.

**§5 Implications and limitations (0.5–0.75 p).** Keep the weak-spot recipe and give it the correct
strength: supported by TimesFM's generator reading and the retained set (Gap 7), one model family
validated. Keep benchmark blindness but mark it a proposal. **Add a dedicated limitations
paragraph** (this is what keeps a 4–7 page paper honest): synthetic tone probes; two models; endpoint
origin comparison; no measured loss share on the degenerate slice (link 2 = hypothesis); one
corpus type never touched (the pole is a synthetic-probe phenomenon here, not yet shown on a real
benchmark). Reference the T5 real-data thread only as future work.

**What to cut wholesale** (to appendix or drop): `P16h` C¹-smoothness and the radial-spike
epiphenomenon; `P16i` radial 2×2; `P16l` state-predicts; `P16p` full response curve; `P16q`
2-D field visualisation; `P16s` beyond-PC1 numerics. These are excellent forensics but each costs
half a page and none is needed for the claim. Also cut the parent programme's share/predictability
results (`P8`, `P13`, `P14`, `P15`, `T1`–`T5`) to at most one positioning paragraph (T7).

**What must be added** (not currently in the README plan): the three-class taxonomy and null width;
the honest controls (noise anomaly, non-monotone interference); a limitations paragraph; a
pre-registered falsifiable SimTFM prediction; and precise "measure-zero" wording. Roughly 0.5–0.75
page of additions, paid for by the 1.5–2 pages of cutting.

---

## 5. Verdict

**Recommendation: accept-with-major-revision, as a *phenomenon + partial mechanism* paper.**

The core empirical contribution is strong and, unusually for a workshop submission, reproducible:
a sharp, patch-lattice-aligned, cross-model failure set on which a zero-parameter baseline beats a
231M-parameter foundation model (C1–C2, C5, C6, C10, C12, C13, C18 all directly supported, mostly
across two architectures). That alone is a publishable workshop paper, and the dense sweep figure
carries it.

The paper as currently scoped in the README over-reaches on three fronts, each of which is
contradicted by its own evidence: (i) the mechanistic punchline "the boundary is geometric, not a
trained classifier" (Gap 1 / T1 / T6), (ii) the universal mixture claim "any null-band power drags
the trained bands down" (Gap 2 / T2), and (iii) the origin framing "one large rescale of a generic
axis + thin carving" (Gap 4 / T3), which conflicts with `P16s`'s own orthogonality and "bigger than
expected" findings. A fourth, link 2 (zero loss share), is a hypothesis masquerading as a mechanism
because the decisive controlled experiment has not been run (Gap 3).

None of this sinks the paper — it reallocates it. If the authors (a) demote the geometric-boundary,
universality and rescale claims to explicitly-labelled hypotheses, (b) report the noise, non-monotone
and partial-null controls in the paper rather than leaving them to be discovered, (c) fix the
"~90° carrier" conflation (T4), and (d) spend the recovered space on a limitations paragraph and a
falsifiable SimTFM prediction, the result is a clean, honest 6-page paper with one high-weight figure
and one mechanism figure. If instead the current assertive language ships, the review will hinge on
a single citation to `P16q`, and the mechanism section will not survive.

**Bottom line**: the *observation* is a contribution; the *mechanism* is 70% established and 30% a
narrative, and the paper's page budget should be allocated in that proportion.
