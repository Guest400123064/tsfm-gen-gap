# Reviewer 2 — practitioner (TSFM in production)

I run a forecasting stack on real telemetry — load, weather, process sensors — and TimesFM 2.5 and
Chronos-Bolt are both in the candidate pool I benchmark every quarter. I am not the audience for the
representation dissection; I am the person who has to decide on Monday whether the finding changes my
deployment. I read the thesis README and the evidence journal (`tsfm-freq-bias/experiments/README.md`,
P16–P17, T1–T5).

**Short version.** The phenomenon is real, well controlled, and reproducible on my own hardware in ten
seconds. But the paper's own "practitioner checklist" is not yet something I can run on my signals, and
every real-data number in the parent repository currently points the other way. I would cite this
result; I would not yet act on it — and the difference between those two is two experiments.

---

## 1. What I took away

### The claim, as I restate it

For any patch-based TSFM with patch size `k`, the *signals that are invariant under a shift of `k`
samples* form a lattice on which the model's learned read-out is untrained except at a small surviving
set. On that lattice — and only there — the forecast collapses: `r(b=6) = 0.006`, `r(6.0)=0.0058` vs
`r(5.9)=0.75` (`P16d`). Repeating the last patch is the *exact* continuation there and scores `r = 1.0000`
at all 15 bands (`13_pretrained` Arm 3). The surviving set is model-specific — TimesFM keeps
`{1,2,4,8}`, Bolt keeps `{2,4,8}` — and the failure is a *misrouting*, not a blanking: at `b=5` the
forecast keeps 55% of the truth's energy at the wrong frequencies (5.33 + 4.58), at `b=6` 34% in
side-lobes (`P16g`).

### The three numbers I actually care about — and they disagree

1. **The pole survives noise.** The clean-tone sweeps are noiseless, but the `13_pretrained` noise arm
   injects white noise up to `σ = 0.4` and `b=5` still reads 0.12 / 0.11 / 0.05 / 0.05. So "my data is
   never exactly periodic" is *not* a defence at a 14% noise-power fraction. This is the single most
   important line for me and it is buried in an appendix table.
2. **The pole is razor thin in frequency.** Half-width 0.02–0.06 band units. At `b ≈ 5–6` that is a
   period tolerance of **0.3–1%**. Nothing on my lines has a cycle stable to 1% over a 256 h context.
   This is the paper's best argument that the failure is measure-zero — and the paper never states it in
   period-stability terms, which is the only form I can check.
3. **Interference is broad, not thin.** A locked component *plus other components* drags the good bands,
   and the dose sweep says share 0.25/0.5/0.75 → retention 0.957/0.323/0.056 (`P16n`). If that generalised
   off the all-integer mixture family it would be the practical failure mode. But `P16n` also finds
   `{6}` **raises** host 4 to 1.22 and `{10}` is worst at 0.09/0.07, and `P16o` finds Bolt's nulls 5/7
   **enhance** the host 1.13–1.49. The README's summary ("any null-band power drags the trained bands
   down, graded by the null's share") is not what the log says.

Point 2 says "you are almost certainly safe"; point 1 says "noise does not save you"; point 3 says
"when it happens it is graded and partner-dependent". The paper does not tell me which of these governs
my exposure. That is the review.

### The load-bearing gap for me

Every experiment on both models is a **pure-tone probe** or an **all-integer-coefficient mixture**. The
signal family is exact-to-float32 patch invariance. My signals are not in that family, and the paper's
own real-data programme makes that concrete: in `T5` the electricity corpus's 24 h clock sits at
`b = 0.667` and its 7 d clock at `b ≈ 0.095` — **neither is an integer**, so the degenerate slice is
never exercised, and the model does fine there (MASE 0.60 controlled / 0.94 blocked, beating the
seasonal-naive denominator). So the repository contains a real corpus that is *provably off-lattice*
and behaves normally. That is consistent with the theory and useless for deciding my exposure. The
paper needs a corpus that is *on* the lattice, not an argument that benchmarks miss it.

### Answers to the questions I came in with

- **Actionable recipe?** No, not as written — see §3.1. The phrasing points at the wrong set.
- **Why care about exactly-periodic inputs?** Because (a) noise does not rescue them, (b) resampling /
  aggregation / simulation can make a physical period land exactly on the grid, and (c) a
  measure-zero-per-unit failure can be *perfectly correlated* across a fleet (`§3.3`).
- **Missing experiments?** A detuning × noise basin at the pretrained level; one real or resampled
  on-lattice case with MASE; a fine-tuning intervention; an input-side risk screen (`§4`).
- **Do the numbers translate?** No. `r` is a 32-sample energy retention; nothing in the paper is in
  MAPE/MASE (`§3.5`).
- **Overclaiming from two models and tones?** Yes on generality, and — more importantly for me —
  the README's summary overclaims relative to its own P16n/P16o (`§3.10`).

---

## 2. What's useful NOW

1. **The probe harness itself is the deliverable, not the checklist.** `13_pretrained/scripts/probe.py`
   runs the whole band battery against a checkpoint in ~10 s on a GTX 1070. That is the artifact I
   want in the supplementary material with a documented CLI, because the honest recipe is "probe the
   model you are about to deploy", not "read the training-data section of its paper". I can run it on
   my checkpoint, my context length, my sampling interval this afternoon.

2. **Patch size is now a model-selection criterion.** This is genuinely new to my bake-off. A model
   with a different patch moves the risky physical periods (see the lookup in §3.1), so "which
   checkpoint" now has a signal-geometry term in it. And it gives me a *mitigation* the paper does not
   state: choose the aggregation interval so the offending period is off the lattice. For TimesFM
   (`k=32`), a 30-min feed puts a 5.33 h cycle exactly at `b=3` and a 3.2 h cycle at `b=5`; feeding
   45-min data moves both off the integers. This is cheap, verifiable, and directly implied by the
   mechanism. **State it in the paper.**

3. **The robustness checks hold where it matters.** `normalize_inputs` on/off (`Δr = 7.7e-8`), 8×
   amplitude sweep (±0.01), all 10 quantile columns, both heads, dense 0.1-band sweep with 32 phases.
   These are the checks that decide whether I distrust a result, and they pass. The `normalize_inputs`
   one especially: my pipeline runs ReVIN-style normalization and I would have assumed it washed the
   input geometry out. It does not.

4. **"Persistence gate" as an operational detector.** On the degenerate slice, repeat-the-last-patch is
   the *exact* continuation (`r = 1.0000`, `Δk = 0`). That means a naive-baseline delta check on every
   unit's own history is a free, model-agnostic screen for this class of failure, and it belongs in a
   deployment pipeline regardless of whether this paper is right. I already run one; this result raises
   its priority.

5. **The 12_pm_graft results (G1–G3) tell me the failure may be a fine-tuning problem, not an
   architectural one.** A single-carrier rotation is learned nearly perfectly by the small model
   (`Δk 0.0068`), and `G2`/`G3` show complexity sets the learning *schedule* rather than the fixed
   point. If that transfers, the pole is fixable with data — which is the practitioner's only real
   question, and it is answered nowhere for a pretrained model (§4.4).

---

## 3. What's missing before I'd act on it or cite it

### 3.1 The recipe is not a checklist, and read literally it points at the wrong signals

> "the singular set is the signals whose period divides the patch size"

Mathematically defensible (`k/P ∈ ℤ` allows `P = 6.4`), operationally backwards. Every engineer reads
"period divides the patch size" as the integer divisors of `k`. For TimesFM (`k = 32`, 30-min feed,
patch = 16 h) those divisors are `P ∈ {16 h, 8 h, 4 h, 2 h, 1 h, 0.5 h}` — and the *actual* risky set is
`P = 16 h / n` for integer `n ∉ {1,2,4,8}`, i.e. **5.33 h, 3.2 h, 2.67 h, 2.29 h, 1.78 h, 1.6 h, …**
The literal reading misses every one of those, including the ones TimesFM actually destroys.

Concretely, a practitioner checklist needs:

- the rule stated as **"your component's period is an exact submultiple of the model patch"**, i.e.
  `k/P ∈ ℤ`;
- a **lookup table** of sampling interval × model patch → risky physical periods (16 h/n at 30-min for
  TimesFM; 8 h/n at 30-min for Bolt's `k=16`; a different table at hourly);
- model patch sizes for the models in play *as deployed* (TimesFM 2.5: 32/512; Bolt: internal, not a
  knob, and it can change if I fine-tune or use a different checkpoint);
- an answer for **multi-component signals**: the screen must be per-component, and needs a power-share
  threshold, which is exactly the number §3.4 has not pinned down.

And the second clause — "its content was never in training" — is **unauditable**: no practitioner can
inspect TimesFM's or Bolt's real-data diet. Worse, the empirical surviving sets are not predictable
from the phrase either: Bolt does **not** keep `b=1` (period = its full patch 16) even though 16 divides
16; it reads 0.83, the low-pass floor (`P16d`). So the recipe's theory → prediction step fails on the
one cross-model test it has. The honest, usable form is: **"the survival set is model-specific; run the
probe"** — which is a fine recipe, but it is not the one the paper advertises, and it needs the probe
packaged as a tool.

### 3.2 The measure-zero framing is self-undermining, and the paper's own best answer is not used

"We sample the continuum and hit the lattice with probability zero" is, to a deployment engineer, an
argument that the bug does not exist. Meanwhile the evidence journal contains the two facts that
rebut that reading (noise arm; and the fact that the collapse is a *content* failure — the model is
still broken at `σ = 0.4` when the patches are demonstrably not identical). The README's
"weak-spot recipe" section needs to be replaced by: *the failure region is thin in frequency
(detuning tolerance ~0.5–1%) but it is not thin in noise, not thin in band-share once a component is
locked, and it is exactly where simulated / resampled data lives.*

I cannot find, anywhere in either repo, the **detuning tolerance expressed as period stability over
the context**, which is the only version I can test against my clock drift. The measured half-width
(0.03 band units at `b=6`) implies a component must hold its period to ~0.5% across 512 samples. I
believe that number; I want it *derived and plotted*, not inferred by me from a bullet.

### 3.3 Fleet correlation makes "measure-zero" irrelevant to me

My exposure is not the measure of the failure set in signal space; it is the fraction of deployments
inside it. All my meters share an aggregation interval and, often, a physical cycle. So a
measure-zero-per-signal condition is either **0% or 100% of the fleet** — correlated, not diluted. A
probability argument over signals says nothing about that. One paragraph in the paper would fix it.

### 3.4 The mixture dose-response is stated more cleanly than it was measured

The README bullet "25% share → 96% retention; 50% → 32%" is one fixed partner pair in `P16n`, whose own
entry records `{6}` *raising* host 4 to 1.22, `{10}` worst at 0.09/0.07, and the explicit falsification
of clean grading by null depth. I need to know the *worst partner for a given share*, or at least the
spread, before I can put a power-share threshold in a screen. As written, I would design a margin off a
number that is the best case.

### 3.5 My metrics are absent

`r` is a band-energy retention of a filtered coefficient, closest to "does the model reproduce this
component at all". I report MASE/sMAPE/WQL against seasonal naive. The only bridge available to me:
for a component carrying power share `w`, with retention `r` and phase-aligned amplitude `k̂`, the
forecast's excess MSE on that component is `w·(1 + r − 2k̂)` in units of the component's power — which
at `b=6` (`r=0.006`, `k̂=0.021`) is ≈`0.96w` and at `b=5` (`r=0.139`, `k̂=−0.293`) is ≈`1.73w`. So a
locked component carrying 30% of the power costs the model roughly like predicting that component's
mean. That is a real, defensible translation — **give me the table**, and give me the measured MASE of
TimesFM vs persistence and vs seasonal naive on a series with a locked component, not the derivation.

### 3.6 "Persistence beats the FM" is not stated in my language

It is true and it is exact on the slice — but "repeat the last patch" is not a model I would ever
deploy, and on the composite signal (a locked component plus anything else) persistence is *not* the
relevant competitor. The sentence I need is: *"on a signal with a locked component, TimesFM/Bolt shows
MASE X while seasonal naive shows Y and a classical model (ETS/Theta/ARIMA) shows Z"* — the same
comparison already built in the parent repo's `T5` baseline. Right now the headline reads as a
rhetorical win over a strawman baseline; that undersells the finding, because a 200M-parameter model
being beaten by the *optimal trivial rule* is damning — it just needs to be said in a metric I report.

### 3.7 No intervention — the question that decides everything

For me, the result is either "deployment blocker" or "fine-tuning footnote", and only one experiment
separates them: fine-tune TimesFM/Bolt on the degenerate slice (the `12_pm_graft` recipe already
exists) and re-measure `r` and MASE. `G1` says a rotation is learnable on the small model, which is
encouraging; but `T5` step 4 says adding synthetic tone windows at a band made the *real* band at that
band **worse** (interference, 24–90× dominance of the tone over the band's real content). So "just add
data" is demonstrably not safe on real corpora. The paper must not imply it is; and a practitioner
holding this paper would reasonably ask for exactly this experiment before spending fine-tuning
budget.

### 3.8 The detection tool is inside the model, not at the input

`P16l` offers `cos_null` as "a usable early-warning detector" (Spearman ~0.61 for `Δk`) — but that is a
hook on block-19 states, i.e. it requires me to instrument the network. What I need is an **input-side
screen**: given a series, sampling interval and model patch, report (a) components within `ε` of the
lattice, (b) their power shares, (c) predicted retention from a probe run, (d) the naive-baseline
delta. The project has every ingredient; nobody has assembled the tool.

### 3.9 Protocol scope

One-patch-ahead horizon (32 samples), median head, context 512, univariate, no covariates, no
fine-tuning. My production horizons are 96–720 and my data is multivariate with exogenous regressors.
Nothing in the paper tells me whether the pole survives a long-horizon direct decoder, or whether
context length changes the detuning tolerance. `P16d`/`P16b` suggest it is stable across context
(probe_bolt ctx 512 vs 2048), which helps, but the horizon axis is untested.

### 3.10 Generalisation from two models

Two models, one loadable checkpoint each, and — per `P16b`/`P16o` — *different mechanisms* (TimesFM
misroutes and keeps ~half the energy; Bolt drops the null component wholesale). "A general patch-based
TSFM phenomenon" is not supported by two co-designed patch models with different failure anatomy,
especially when the surviving sets differ. The most informative missing control is a **non-patch**
tokenizer (original Chronos T5 value-tokenization / any point-wise encoder): the mechanism claims to be
about patch invariance, so the theory predicts no pole there. That single negative control would do
more for the practitioner claim than a third patch model.

---

## 4. Experiments / deliverables I'd ask for, ranked

1. **Risk-screen CLI (input side), with the probe repackaged.**
   Input: series, sampling interval, model config (or a loaded checkpoint). Output: per-component
   distance to the lattice, power share, predicted `r` from a 10-s probe run, and the naive-baseline
   delta. Ship the `k/P` lookup table for TimesFM `k=32` and Bolt `k=16` at 2–3 common sampling
   intervals. *This is the difference between a paper and a tool, and it is a day of work on top of
   `probe.py`.*

2. **Detuning × noise basin at the pretrained level, in physical units (decides my exposure).**
   Sweep `b` across `[4.5, 6.5]` at fine resolution × injected `σ ∈ [0, 1]` on TimesFM and Bolt, and
   report the *basin* — how far off the lattice and how much noise is needed to restore `r > 0.9` —
   plotted as period stability (%) vs noise fraction. If the basin is a 1%-wide knife edge at realistic
   noise, I will treat this as a curiosity. If noise *widens* the basin, or if the razor persists to
   `σ = 1`, it is a deployment blocker. Only this experiment answers the "real data is never exactly
   periodic" objection in a form I can act on.

3. **One real or realistic on-lattice case, with MASE (decides whether it happens to me).**
   Take a real series, resample/aggregate it (or construct data from a physics simulator / digital twin)
   so a known cycle lands exactly on `k/n`, and report MAPE/MASE for TimesFM, Bolt, seasonal naive,
   persistence, and one classical model — before and after the re-gridding mitigation of §2.2. The
   repository has the MASE machinery (`T5`) and the Monash loader; what it lacks is the on-lattice
   construction. A *simulated* series is a perfectly legitimate choice of corpus here and is arguably
   the most common real-world route to exact periodicity.

4. **Fine-tuning intervention on a pretrained model (decides whether I have a remedy).**
   Reproduce `G1`'s learnable-rotation result on TimesFM 2.5 (LoRA or full) with the degenerate recipe,
   then test whether the fix transfers to a real probe — i.e. whether injecting the degenerate slice
   repairs the pole *without* the `T5`-step-4 interference penalty on the rest of the spectrum. A
   before/after `r(b)` and MASE table is the whole deliverable.

5. **Metric-translation appendix.** The `w·(1 + r − 2k̂)` accounting plus measured MASE for a
   band-share ladder (`w = 0.05/0.1/0.3`), so my monitoring thresholds have a basis.

6. **One non-patch control.** Any point-wise/value-tokenized model, probed identically. Predicts "no
   pole" if the mechanism is patch invariance. This also bounds the generality claim to something I
   believe.

7. **Fix the README's mixture and surviving-set sentences** to match `P16n`/`P16o` (partner-specific,
   bidirectional interference; Bolt drops rather than misroutes) and state the partials (`b=3` 0.76,
   Bolt's `b=6` 0.14). Cheap, and it is the difference between "the authors measured this" and "the
   authors picked the clean cells".

---

## 5. Verdict

**Borderline (weak accept for a workshop as a phenomenon paper; reject as a deployment-relevant
claim).** The phenomenon is striking, the controls that I would have demanded are already there
(normalization, amplitude, quantiles, two patch sizes), and the probe reproduces in ten seconds on the
GPU I have. For a 4–7-page AI4TS paper, a well-controlled measure-zero failure mode of the two models
everyone deploys is worth a slot.

But I cannot act on it. The advertised checklist points at the wrong signal set as written; its second
condition ("content never in training") is unauditable for the models I actually run; the surviving set
turns out to be unpredictable from the theory (Bolt's `b=1`); `r` never becomes a metric I report; the
only real corpus in the wider project is *provably off-lattice* and behaves normally; and nobody has
tested whether fine-tuning fixes it or whether it survives `σ = 1`. The paper currently proves that
this failure mode is *possible* and explains it well; it does not show it is *reachable* by real
signals or *detectable* by a tool I can run.

**Flips to accept** with (2) — the detuning × noise basin in physical units — plus (3), one honest
on-lattice number in MASE. Either alone materially raises my confidence; both make it a paper I would
cite in a model-selection review rather than in a footnote. Absent (2), the "real data is never exactly
periodic" objection stands unanswered and the paper's practical claim is unsupported by its own
evidence.

**Would flip to reject** if the basin turns out to be a ~1%-wide knife edge at zero noise and closes
below `σ ≈ 0.1` — because then the honest conclusion is the one the measure-zero framing already
implies: interesting geometry, no deployment consequence, and the benchmark-blindness section is a
statement about a set practitioners cannot meaningfully be in.

Two smaller asks that cost almost nothing and would move me a long way: publish the full `r(b)` curve
with `Δk` beside it (not a 5-row excerpt with `r` alone), and state the detuning tolerance as *period
stability over the context*, which is the number I can compare against my instruments.
