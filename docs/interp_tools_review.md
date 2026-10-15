# Interpretability Tooling Review — what to borrow for the pure-tone circuit analysis

Scope: tools and methodology from the mechanistic-interpretability literature that
transfer to our question — *why does a pretrained patch-based TSFM (TimesFM 2.5)
fail at the simplest possible forecasting task, the next-patch continuation of a
pure tone, and where exactly does the band-b content get lost?*

## 0. Framing: our task is the IOI of time series

In NLP, circuit methods converged on a canonical simple task — indirect object
identification — that requires nontrivial computation but has a known ground-truth
algorithm, so any deviation is interpretable (Wang et al. 2023, IOI).
"Next-patch continuation of a pure tone" is the analogous canonical task for
TSFMs, and simpler: the ground-truth circuit is the identity (integer b, copy) or
a rotation on a 2D ring (off-grid b). Two properties make it a *better* circuit
task than IOI:

1. The input lives in a 2D subspace per band (the cos/sin ring), so the whole
   circuit can be projected onto 2D planes — we do not need dictionary learning
   to find features, they are given by the Fourier basis.
2. At integer b all 16 patches are identical, so attention depends only on
   relative position (a per-band Toeplitz pattern) and the network degenerates
   to a per-token deep MLP with residual connections. The circuit to trace is
   small and position-symmetric.

Also note the inversion: in NLP, copy/induction is the *first* thing attention
learns (Olsson et al. 2022, induction heads). A TSFM failing at a degenerate
copy is therefore an anomaly worth a circuit-level explanation, not a limitation
of the task.

## 1. Tool classes, mapped to our questions

### 1.1 Sufficiency / localization — linear readouts (already done)

Logit lens (nostalgebraist 2020), tuned lens (Belrose et al. 2023), linear
probing (Alain & Bengio 2016). These answer "is the information present at layer
L?" — sufficiency, not causality. Our `where_info_dies` (P16e) is exactly this:
phase R² ≈ 1 through block 20, so the information survives; the failure is
downstream. Nothing more to borrow here beyond the caveat that sufficiency
probes cannot see amplitude-selective loss.

### 1.2 Causal localization — activation patching / interchange interventions (the workhorse)

Activation patching (Vig et al. 2020 causal mediation; Meng et al. 2022 ROME;
Wang et al. 2023 IOI protocol; Geiger et al. 2021 interchange interventions):
run the model on a clean/corrupted input pair, replace one component's activation
with the clean-run value, measure Δ(metric). Produces a component × layer
contribution table = a causal graph.

Borrow: the IOI clean/corrupt protocol, with our own pairs —
(b=6, b=5.9), (b=6, b=4), (same band, two phases), and the constant-series
corrupted run. Metric: r / complex band read-out (we already have it
differentiable). Our in-repo splice machinery (`patching.py`) already implements
this; what is missing is the *systematic sweep* over (layer, component) and the
graph output.

### 1.3 Circuit discovery — path patching, ACDC, attribution patching

- Path patching: patch a component's activation *as seen by one specific later
  component* (Wang et al. 2022; Goldowsky-Dill et al. 2023) — finer than
  activation patching, distinguishes "matters for the head" from "matters for
  block 20".
- ACDC (Conmy et al. 2023): search over the subgraph by iteratively pruning
  edges whose patching causes no metric change. Expensive (many forward passes).
- Attribution patching / EAP (Nanda 2023; Syed et al. 2023, EAP-IG): linear
  approximation of the patching effect from one backward pass, scores all edges
  at once. Cheap pre-screen; validate the top edges with exact patching.

Borrow: **EAP-IG as the pre-screen** (our model is small enough that one
backward pass per clean/corrupt pair is trivial), then exact path patching on
the surviving edges. Caveat, to be stated in any write-up: faithfulness metrics
of these approximations are themselves contested (Miller et al. 2024,
"Transformer Circuit Faithfulness Metrics Are Not Robust") — EAP results are a
search heuristic, exact patching is the evidence.

### 1.4 Geometry — residual-stream framework and non-basis-aligned subspaces

Elhage et al. 2021 (A Mathematical Framework for Transformer Circuits): residual
stream, QK/OV decomposition, path expansion. This is the right language for our
per-layer 2×2 Jacobian plan (Section "circuit plan"): restrict the linearized
path to the 2D tone subspace and read off per-layer rotation + gain — the
"Narrow turn × head fold" (P16h) becomes per-layer numbers. Caveat: SiLU and
per-patch norms make the exact path expansion nonlinear; the 2×2 restriction is
a linearization, valid near the ring.

Distributed alignment search (Geiger et al. 2024; Wu et al. 2024 pyvene):
causally validate that a *non-basis-aligned* subspace (found by rotation search)
carries a causal variable. Our carrier direction is precisely a non-basis-aligned
subspace — currently found by PCA (P17), validated only correlationally. DAS is
the principled way to turn "the carrier direction" into a causally certified
object; keep it as an option if reviewers push on the PCA definition.

### 1.5 Feature analysis — sparse autoencoders (position, not adoption)

SAE line: Bricken et al. 2023, Cunningham et al. 2023, Templeton et al. 2024.
Time series applications now exist:

- Mishra 2026 (arXiv 2603.10071): TopK SAEs on Chronos-T5-Large; 392 single-
  feature ablations with CRPS. Finds a depth hierarchy (early layers = low-level
  frequency features, mid-encoder = causally critical change-detection features)
  and concludes **Chronos-T5 relies on abrupt-dynamics detection rather than
  periodic-pattern recognition** — directly prefiguring our pure-tone failures,
  but stated from feature statistics, not circuit causality.
- Yıldırım 2026 (arXiv 2605.05151): SAEs on PatchTST post-GELU FFN activations;
  finds **no superposition needed** — sparse, stable representations,
  interventions barely perturb forecasts — which helps explain why linear models
  compete. Consistent with our observation that the tone circuit degenerates to
  a shallow per-token map.
- Kitharidis et al. 2025 (arXiv 2511.21514): adapts activation patching +
  attention saliency + SAEs to time series *classification* transformers; causal
  graphs over attention heads/timesteps.

Adopt? **No SAEs for us**: training them on TimesFM 200M exceeds this GPU, and
our features are given by construction (Fourier basis on a 2D ring) — dictionary
learning would rediscover the ring. The SAE papers are for positioning: we are
the causal-precision complement to their statistical findings. The forecasting
side of TS mech interp currently has probes (Yu et al. arXiv 2510.19236) and
SAE statistics; **no one has traced a forecasting failure mode causally
component-by-component** — that is the gap we fill.

### 1.6 Attention analysis

Induction-head-style pattern inspection (Olsson et al. 2022) + head knockouts.
For integer-b tones the pattern is a per-band Toeplitz matrix (see §0); recording
it is nearly free and it is the one part of the circuit we have never looked at.
Expected outcome: either the failing bands show a structurally different pattern
(attention hypothesis) or the patterns are inert and the whole story is in the
tokenizer→FFN→head path (per-token-MLP hypothesis) — both are decisive.

### 1.7 Validation methodology

- Causal scrubbing (Chan et al. 2022): replace all activations *not* in the
  proposed circuit with resampled ones; the metric must be preserved if the
  circuit is complete. The rigorous "is this the whole circuit" test; cheap
  version on our task is feasible (few positions, band content known).
- Null-model controls and faithfulness caveats (Miller et al. 2024; Sharkey et
  al. 2025 open problems) — the field's current hygiene standards.

## 2. Libraries — borrow conventions, not dependencies

| Library | What it is | Fit for us |
|---|---|---|
| TransformerLens (Nanda & Bloom 2022) | Hooked GPT-style models, one-stop circuit tools | No — TimesFM is not a supported arch; retrofitting is more work than our hooks |
| nnsight (Fiotto-Kaufman et al. 2024) | Tracing/remote intervention framework | Possible, but our `where_info_dies` hooks already do the capture; adds a dependency for no new capability |
| pyvene (Wu et al. NAACL 2024) | Declarative interventions on arbitrary torch modules + DAS | The only candidate with real added value: standard patching semantics and DAS subspace search. Adopt only if/when we need DAS (§1.4); otherwise our splice machinery is equivalent and already tested |
| Captum (Kokhlikyan et al. 2020) | Attribution methods (IG etc.) | Not needed; EAP-IG is ~30 lines of autograd |

Verdict: stay on the in-repo hook/splice machinery (already validated against
`TimesFM.forecast`); adopt the *protocols and metrics* (IOI clean/corrupt
patching table, EAP-IG pre-screen, causal-scrubbing completeness check) rather
than the libraries. Environment discipline is a standing constraint and none of
these libraries changes what we can measure.

## 3. Borrowing plan (concrete)

1. **EAP-IG pre-screen**: one backward pass per clean/corrupt pair scores every
   (component, layer) edge; rank and keep the top ~20.
2. **IOI-style exact patching** on the kept edges (activation + path level),
   metric = r and complex khat; output a causal graph per band class
   (survivor / null / partial / off-grid), not just b=5/6.
3. **Elhage-style 2×2 per-layer Jacobians** restricted to the band subspace
   (rotation + gain per layer) — the geometric trace of the circuit.
4. **Attention census** (Toeplitz patterns per band) as the decisive control
   for the attention-vs-MLP question.
5. **Causal scrubbing** on the final proposed circuit for the two cleanest
   cases (one survivor band, one deep null band).
6. **DAS on the carrier** only if the causal tests leave doubt about the
   PCA-defined direction; otherwise document PCA as our definition.

Positioning sentence for the paper: *we trace, component-by-component, the
circuit by which a patch-based TSFM routes a pure tone into a readout-side dead
direction — the first causal circuit analysis of a forecasting failure in a
foundation model, complementing the SAE-statistical picture (Mishra 2026,
Yıldırım 2026) and the probe-based frequency-bias literature (Yu et al. 2025).*

## 4. References

NLP mech interp:
- Elhage et al. 2021, A Mathematical Framework for Transformer Circuits — https://transformer-circuits.pub/2021/framework/index.html
- Olsson et al. 2022, In-context Learning and Induction Heads — https://arxiv.org/abs/2209.11895
- Wang et al. 2023, Interpretability in the Wild: a Circuit for IOI in GPT-2 small — https://arxiv.org/abs/2211.00593
- Goldowsky-Dill et al. 2023, Localizing Model Behavior with Path Patching — https://arxiv.org/abs/2304.05969
- Conmy et al. 2023, Towards Automated Circuit Discovery for Mechanistic Interpretability — https://arxiv.org/abs/2304.14997
- Syed et al. 2023, Attribution Patching Outperforms Automated Circuit Discovery — https://arxiv.org/abs/2310.10348
- Nanda 2023, Attribution Patching: Activation Patching at Industrial Scale — https://www.neelnanda.io/mechanistic-interpretability/attribution-patching
- Chan et al. 2022, Causal Scrubbing — https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing
- Meng et al. 2022, Locating and Editing Factual Associations in GPT (ROME) — https://arxiv.org/abs/2202.05262
- Geiger et al. 2021, Inducing Causal Structure for Interpretable Neural Networks — https://arxiv.org/abs/2112.00826
- Geiger et al. 2024, Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations — https://arxiv.org/abs/2303.02536
- Belrose et al. 2023, Eliciting Latent Predictions from Transformers with the Tuned Lens — https://arxiv.org/abs/2303.08112
- Bricken et al. 2023, Towards Monosemanticity — https://transformer-circuits.pub/2023/monosemantic-features/index.html
- Cunningham et al. 2023, Sparse Autoencoders Find Highly Interpretable Features in Language Models — https://arxiv.org/abs/2309.08600
- Templeton et al. 2024, Scaling Monosemanticity — https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
- Miller et al. 2024, Transformer Circuit Faithfulness Metrics Are Not Robust — https://arxiv.org/abs/2407.08734
- Sharkey et al. 2025, Open Problems in Mechanistic Interpretability — https://arxiv.org/abs/2501.16496

Tools:
- Nanda & Bloom 2022, TransformerLens — https://github.com/TransformerLensOrg/TransformerLens
- Wu et al. 2024, pyvene (NAACL demo) — https://aclanthology.org/2024.naacl-demo.16/
- Fiotto-Kaufman et al. 2024, NNsight and NDIF — https://arxiv.org/abs/2407.14561
- Kokhlikyan et al. 2020, Captum — https://arxiv.org/abs/2009.07896

Time series mech interp (the gap we extend):
- Mishra 2026, SAEs on Chronos-T5-Large — https://arxiv.org/abs/2603.10071
- Yıldırım 2026, SAEs on PatchTST (no superposition needed) — https://arxiv.org/abs/2605.05151
- Kitharidis et al. 2025, mech interp adapted to time series classification — https://arxiv.org/abs/2511.21514
- Yu et al. 2025, frequency bias in TSFMs (probe-based) — https://arxiv.org/abs/2510.19236
