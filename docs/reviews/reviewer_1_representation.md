# Reviewer 1 — representation / geometry

**Recommendation: borderline (reject in the current framing; conditional accept if reframed and the
missing causal experiments are run).**
Confidence: high on the phenomenon, medium on the mechanism, low on the "benchmark-invisible"
implication.

---

## 1. Summary of the claimed contribution (in my own words)

The paper argues that pretrained patch-based time-series foundation models (TSFMs) are *not*
uniformly good "in the middle" of the frequency continuum and bad "at the edges". Instead they are
smooth almost everywhere and **catastrophically broken on a thin lattice tied to the model's own
patch size**: if a signal completes an exact integer number of cycles per patch, every patch in the
context is bit-identical, so the context carries no drift information, and the model's forecast on
that slice is either garbage or a wrong-frequency "misrouting". The authors claim this failure set is
(almost) never hit by random sampling, so aggregate benchmarks miss it, while a trivial baseline (copy
the last patch) solves it exactly. They then offer an end-to-end mechanism story: the degenerate
slice is untrained except where the training distribution's integer-period generators happen to align
with the patch (TimesFM `{1,2,4,8}`, Bolt's set tracking its own patch); on the slice the stack
collapses to a single-patch function (positions are bit-identical); the information reaches the last
block but points along a shared ~90°-rotated "carrier" direction the head does not sense; block 20
subtracts a roughly content-blind ~45% "carrier tax"; and finally the *seed* of the carrier is
initialization-generic while its *dominance* and the routing are learned ("rock vs carving"). The
practical payload is a public weak-spot recipe and a plea to measure coverage on the discretization
lattice rather than in frequency mass.

The underlying evidence lives in the parent project `tsfm-freq-bias` (run log `experiments/README.md`,
P16* series and the `12_pm_graft` G* series). I checked each link of the chain against that log.

---

## 2. Strengths (top 3)

**S1 — The localization of the failure is unusually rigorous for a workshop.**
The readout-side claim is backed by a genuine chain of mutually constraining experiments, not a single
correlational observation: the band information is linearly recoverable at every layer
(P16e, `where_info_dies`), causal patching shows no "sink" and a near-orthogonal head gradient
(cos(∇E₆,d)=+0.012 vs +0.763 for b=4, P16f); the radial rescue/break 2×2 establishes the failure is
**purely directional** — magnitude is neither necessary nor sufficient (P16i); and the "norm spike" is
demoted to an epiphenomenon. That is four independent handles (probe, patch, rescale, layer) converging
on a directional readout defect. Most workshop mechanism papers have one.

**S2 — The patch-size dependence is a genuinely new axis and the cross-model check is well designed.**
P16d shows the surviving sets follow *each model's own lattice* (TimesFM {1,2,4,8} on k=32, Bolt
{2,4,8,16} on k=16), dissolving the initial "shared {1,2,4,8}" coincidence. "High vs low frequency"
does not predict this; patch geometry does. This is the paper's most original and most falsifiable
claim, and it was reached by explicitly killing an earlier framing (P16b overrode P16; P16d overrode
P16b). That kind of self-correction is exactly what makes a mechanism claim trustworthy.

**S3 — Reporting hygiene and negative results.** The log reports the awkward outcomes (two intervention
runs where the manipulation backfired, T5-step3/4), records its own sign bug (P14) and censoring
artifacts (P15, P16), keeps fit gates/oracle controls, and drops results that fail them. For a
4–7-page workshop paper the discipline is above average and I did not find a result that looks
cherry-picked from the journal.

---

## 3. Weaknesses / loopholes, ranked by severity

### W1 (critical) — The central causal link "training support determines the surviving set" is not tested; it is inferred from two models that share a training diet.

The thesis sentence is "the surviving subset is the training support on that set (readable from the
training-data section of the model's paper); everything else is a pole." The only support is:
(i) P16c reading TimesFM's appendix A.8 ("draws integer periods p ∈ {4,8,16,32} → b ∈ {1,2,4,8}")
and Chronos's KernelSynth table, and (ii) noticing the observed set happens to match that prediction.
**No experiment manipulates the training diet or the patch size and observes the surviving set move.**
This is precisely the controlled SimTFM test the journal promises and never runs ("Next: the controlled
SimTFM test", P16c; "Next: the controlled SimTFM patch-size experiment", P16d) — and it is still
unchecked in both the thesis roadmap and the log. Until it exists, "training support → surviving set"
is an analogy between two facts, not a mechanism. Two co-designed models with the same integer-period
synthetic convention (P16b notes both "use the same discrete-integer-period convention") are not
independent evidence for it; they are one data point about the recipe and one about patch size.

This is the single change that would move the paper from "intriguing phenomenology" to "mechanism".

### W2 (high) — "Measure-zero, benchmark-invisible" is claimed far more strongly than the evidence supports, and the paper's own data contradict the clean dichotomy.

Three separate problems, all grounded in the log:

1. **The failure is graded, not a measure-zero set of point failures.** The paper's own headline
   admits partials (r(3)=0.76, r(12)=0.61 for TimesFM; P16o: **b=6 is a PARTIAL null for Bolt, S=0.14**,
   in a "graded" untrained set {6,10,14}) and the mixture result is explicitly a **dose–response**
   (P16n: share 0.25/0.5/0.75 → retention 0.957/0.323/0.056) and a **distance-to-integer** effect
   (half-widths 0.02–0.06 band units, P16c/P16h). So the object is a *graded basin with a razor core*,
   not a measure-zero pole. A reviewer will notice that the models "fail on a set the paper itself
   shows is graded", and the measure-zero language will read as an attempt to have it both ways.
2. **"Measure-zero" is true of the exact-integer locus, not of the failure region.** Each notch has a
   finite width (~0.02–0.06 band units, P16c/P16h); with ~7 nulls that is on the order of 1–2% of the
   band range — small, but not measure-zero. Meanwhile the **degraded** set is large: P16b's own
   decomposition gives a smooth **low-pass envelope with mean r 0.98→0.51 over b=1→16** off the
   lattice. The README says the models "generalize smoothly across the continuum"; the evidence says
   off-lattice retention is 0.51–0.99 and monotone in band. Smooth-vs-poles is a false clean dichotomy.
3. **"Invisible to every aggregate benchmark" is an argument, not a measurement.** No experiment in the
   journal evaluates a real benchmark (GIFT-Eval / Monash / Chronos benchmarks) and measures how much
   of its series mass sits on the degenerate lattice. The claim rests on "random draws from a continuum
   miss a low-dimensional set", but benchmarks are not uniform draws from a frequency continuum —
   they are natural series with strong harmonic/calendar structure. The journal's own real-data thread
   (T5) finds no such pathology on electricity demand, which cuts the other way. As written,
   "benchmark-invisible" is unfalsifiable in the submitted form.

### W3 (high) — The terminal links of the mechanism chain are descriptive analogies, and at least one is contradicted by the authors' own controls.

- **"Carrier tax" is only "mostly" content-blind, and the discriminator is unexplained.** P16r says the
  FFN subtracts ≈0.38–0.47‖h‖ off the carrier "for the tones — {4}/{5}/{6} nearly identical", but also
  that **noise is taxed harder (−0.60 vs −0.45)** and attention is content-selective (~20%). P16q goes
  further and breaks the clean story: white noise has carrier-cos 0.907, *above* the working tones
  (0.703), yet behaves like a working tone — so **the block-20 response is not a function of carrier-cos
  alone**, and the actual "keep vs collapse" discriminator lives in a PC2 that carries only 1.4% of the
  energy (P16q's own open question). P16p adds that the response depends on **norm** as well
  (scale h19(4)×2.25 halves its suppression, −0.59→−0.20). So "content-blind proportional tax" is a fit
  to three of the five probes, with the diagnostic controls (noise, const) breaking it.
- **No causal block-20 intervention.** P16r decomposes branches and reports Δcos, but never performs the
  intervention the "tax" analogy demands: remove/zero the block-20 carrier subtraction (or
  patch in h⊥) and show the **null band's r recovers**, then inject the null direction into a working
  tone and show it breaks. Without that, "tax, not gate" is an interpretation of a decomposition, not a
  causal statement.
- **"Pole", "event horizon", "fold" outrun the geometry.** P16h explicitly finds the manifold is
  **C¹-smooth through the null** (Hölder p ≈ 0.91–1.01 at all 22 layers, no cusp); the sharpness is
  generated in the head's nonlinear map (P16l). A pole/event-horizon metaphor implies a singularity in
  the input→output map. What the data support is "smooth narrow turn in the blocks × sharp fold in the
  head". The colorful vocabulary is the weakest part of the paper and easy for a reviewer to attack.

### W4 (medium-high) — The init claim ("rock vs carving") is a two-point endpoint comparison whose own numbers undercut the metaphor.

P16s compares one trained checkpoint against 4 re-init schemes. What it actually finds:
(i) untrained nets have *some* shared dominant drift direction, but it is **seed-specific and
orthogonal to the trained carrier** (|cos(n̂_tr, n̂′)| ≤ 0.047), and (ii) its PC1 share is 0.19–0.36 vs
the trained 0.93–0.95. So the trained carrier did **not** grow from the init axis — the carving created
a *different* axis. Calling this "the carrier's existence is initialization-generic" conflates "a drift
axis exists at init" with "the carrier exists at init"; they are different objects. A training-
**dynamics** trace (PC1 share, alignment of the running carrier to the final carrier, block-20 Δcos, and
per-band r over many checkpoints) is exactly what would distinguish "generic axis amplified" from "new
axis carved", and it is the promised-but-unrun SimTFM training-dynamics experiment. With 4 re-inits of
one architecture and one trained checkpoint, "amplification and routing are trained" is an inference
from n=1 trained model. Also note P16s's untrained const state is *exactly the origin* by construction
of a bias-free init, so the const-class control is not informative about the trained `f(0)`.

### W5 (medium) — n=2 co-designed models cannot support "general patch-based TSFM phenomenon", and hiding Bolt's partials weakens even the two-model story.

TimesFM and Chronos-Bolt are both decoder-style patch models trained with integer-period synthetic
suites; they are not independent draws from "patch-based TSFM". Moreover the mechanism **differs**
between them (P16o: Bolt *drops* the null component's power wholesale, TimesFM *misroutes* it; Bolt's
carrier PC1 0.61 vs TimesFM 0.90; interference homogeneous vs heterogeneous). So even within the two
models the mechanism is not shared — the paper's "general phenomenon" reduces to "both have a lattice",
which is nearly tautological for patch models. There is **no non-patch TSFM control** (Moirai,
PatchTST, Toto, an S4/RNN continuous-time model) to show the phenomenon is specifically patch-induced
rather than generic to transformer forecasters. And the README's clean statement "Bolt keeps {2,4,8}
and drops 1" omits the **partial** b=6 (S=0.14) that P16o reports — an over-simplification that a
reviewer who reads the log will flag.

### W6 (medium) — The README's mixture claim is contradicted by the project's own mixture results.

The README states: "Mixtures fail nonlinearly: bands are orthogonal in function space and patch-local,
yet any null-band power drags the trained bands down, graded by the null's share." The log says the
opposite in several cells: P16n finds "**6 RAISES host 4 to 1.22**", 7→0.27/0.13, 10→0.09/0.07,
15→0.60/0.32, and explicitly falsifies clean grading; P16o (Bolt) finds odd non-degenerate nulls 5/7
**enhance** the host (1.13–1.49) and 6 drags neither. The only monotone "share → retention" result is
the fixed-pair dose sweep (P16n), which is a much weaker statement than "any null-band power drags".
The paper must weaken this to "interference is usually negative, with partner-specific exceptions that
are not yet explained", or it is contradicting its own appendix.

### W7 (medium-low) — Metric and robustness gaps that make the headline number softer than it looks.

- The headline `r` is a 32-sample energy retention that **conflates amplitude and phase** and, per
  P16m, **leaks ±1 band** (pure-5 reads r32@4 = 0.15 while S128@4 = 0.004). The trustworthy
  frequency-resolved metric (128-sample S) is used only in the mixture work, not in the headline table.
  At b=5 the headline r=0.14 is partly leakage; `Δk` (phase) exists but is not in the table.
- The pretrained probe is a single synthetic family (clean unit-power pure tones), a **single
  checkpoint** (only TimesFM 2.5-200M is loadable through timesfm 3.0.2), and a **single amplitude
  scale**. The README's "not a gradual degradation: it is a pole" needs the off-lattice envelope and
  the amplitude/noise sweeps shown *at the pretrained level*, not only in the synthetic programme.
- The "one-line baseline" (repeat last patch) is *exactly* the right answer only on the degenerate
  slice, so "persistence beats a 200M model" is true by construction of the probe. That is fine as a
  rhetorical point but should be stated as such.

### W8 (low) — Presentation overreach.
"Mount Rushmore", "event horizon", "carving", "pole" are fun but invite the reviewer to check whether
the geometry supports them (it partially doesn't — W3/W4). The title metaphor ("the patch grid is not
neutral") is well supported; the singularity metaphors are not.

---

## 4. Experiments I would require before acceptance

Ranked by how much they would change my verdict.

1. **Controlled SimTFM diet/patch experiment (decides W1,W5).** Train the project's own small
   transformer on integer-period corpora with (a) patch 16 vs 32 and (b) period support {4,8,16,32} vs
   {2..64} vs a non-integer-period suite. Predict and test that the surviving set moves with the *patch
   size* and with the *period support*. This is the missing causal link and is already designed in the
   log (P16c/P16d); it must actually be run. Add a **non-patch** control (S4/RNN or a continuous
   forecaster) and at least a **third** patch model (Moirai / Toto / TimesFM 2.0) so "general patch
   phenomenon" is not n=2 co-designed models.

2. **Training-dynamics trace of the carrier (decides W4).** Over many checkpoints during pretraining
   (or on SimTFM), log PC1 share, alignment of the running dominant direction to the final carrier,
   block-20 Δcos, and per-band r. Show either that the init axis is amplified into the carrier or that a
   new axis is carved; and repeat with more init schemes / widths so "init-generic" is not 4 seeds of
   one architecture. This converts "rock vs carving" from an endpoint to a trajectory.

3. **A benchmark-representativeness measurement (decides W2.3).** Take at least one real benchmark
   suite; for each series measure the power on the model's degenerate lattice (distance to integer
   cycles/patch) and report the distribution. Then, if the set is genuinely rare, construct a
   naturalistic counterexample (e.g. daily/seasonal periodicity aligned to the patch grid) that the
   benchmark suite ignores, and show the FM loses to persistence on it while a standard aggregate
   evaluation does not notice. Right now the claim is asserted, not measured.

4. **Causal readout intervention (decides W3.2).** Ablate/replace block-20's carrier subtraction
   (zero the FFN carrier component, or patch h⊥ in) and show the null band's r recovers; inject the
   null direction into a working tone and show it breaks. Without this, "carrier tax, not gate" is a
   decomposition with no intervention.

5. **Reconcile the mixture grading (decides W6).** Pre-register a hypothesis for why 6 raises host 4 and
   why 5/7 enhance the host for Bolt (candidate variables: partner's own S128, partner carrier depth,
   partner norm), and run the grid that separates them. Report the full r(b) including partials and the
   low-pass envelope, and use the 128-sample S (not the leaky 32-sample r) in the headline table.

6. **Off-lattice robustness at the pretrained level (decides W2.1,W2.2,W7).** Publish the full r(b)
   curve, the amplitude sweep, and a noise sweep for the *pretrained* models, so "smooth everywhere
   except poles" can be judged against the actual background, and report Δk/phase beside r.

If (1) and (2) come back as predicted, the mechanism story is real and I would raise this to accept
with a reframed claim. If they do not, the paper is a careful but purely descriptive phenomenology and
the causal sentences must be removed.

---

## 5. Verdict

**Borderline — reject in the current framing; accept only after reframing and the required
experiments.** The phenomenon (patch-lattice singularities, readout-side directional failure,
patch-size-following surviving sets) is real, reproducible, and well localized, and the analysis
machinery is far above workshop average. But the paper's strongest language—"measure-zero",
"benchmark-invisible", "pole/event horizon", "any null-band power drags", "general patch-based TSFM
phenomenon"—runs ahead of the evidence: the failure is graded (dose and distance-to-integer), the
central causal link (training support → surviving set) is unmanipulated, the init metaphor is undercut
by the authors' own orthogonality number, and n=2 co-designed models with *different* mechanisms cannot
carry a generality claim. The paper is one honest reframing plus two experiments (controlled SimTFM
diet/patch; carrier training-dynamics trace) away from being a strong workshop contribution. As
submitted, I would ask for a major revision.
