# Related work

Draft section for the AI4TS @ AAAI-27 submission *The Patch Grid Is Not Neutral*. Every entry was
checked against arXiv metadata (title, authors, identifier); the audit and its corrections are in the
appendix. Venues are those claimed by each paper's own arXiv comment or by the publisher.

Two framing devices run through the section.

**"Frequency" names six different objects, and papers mix them.**

| | object |
| :-- | :-- |
| **F1** | signal frequency — the Fourier content of the observed series |
| **F2** | function frequency — eigenfrequency of the learned map input→output (the classical *spectral bias* object: NTK / RKHS eigenvalues) |
| **F3** | per-patch phase advance Δφ = 2πb (mod 2π), b = f·k/ctx — what a *patched* model actually consumes |
| **F4** | bandwidth / effective dimension of a band (stable rank, degrees of freedom) |
| **F5** | occurrence / input density — how often a frequency appears |
| **F6** | energy / amplitude of a band |

A high-frequency pure tone is F1-high, but its generating map is a rotation, so **F1 ≠ F2**. The
recurring pattern in the forecasting literature is **F1-language, F6-measurement, F2-citation in the
same paragraph.**

**A bias is a *rate* or a *floor*, and the two are indistinguishable without a reference.** A rate bias
is removable with more training; a floor is a converged defect. Published per-band deficits are almost
always measured against 1.0 or against another model, never against the *conditional mean* of the
corpus under test — so a model correctly hedging an unpredictable band reads as "biased". Our probe is
a signal on which shrinking is exactly wrong, so our deficit is a floor.

---

## 1. Frequency bias in time-series forecasting and TSFMs

| work | separate F1 from F2? | control per-band **power**? | control **predictability**? | see the **patch lattice**? |
| :-- | :-- | :-- | :-- | :-- |
| Fredformer (2406.09009) | no — F1 language, F6 measurement | yes (flips band-power order) | no | no |
| SEMPO (2510.19710) | no — F6, band position explicitly orthogonal | no | no | no |
| FreIE (2510.25800) | no — imports F2, measures F1 | no | no | no |
| Yu et al. SSM (2410.02035) | **yes** — F2 transfer function | no | no | no (not a TSFM) |
| Yu et al. rank structure (2510.03358) | no bias claimed (F4) | n/a | n/a | no |
| Yu et al. design choices (2510.19236) | partial — F1 synthetic + F4 | no | no | **partial** |
| Filter then Attend (2508.20206) | no — F1 measured, F2-flavoured cause | no | no | no |
| FilterNet (2411.01623) | no — F1 / architecture | no | no | no |
| FreEformer (2501.13989) | no — engineering | no | no | no |
| FAiT (2606.01306) | no — F1 / architecture | no | no | no |

- **Fredformer** — Piao, Chen, Murayama, Matsubara, Sakurai, *Frequency Debiased Transformer for Time
  Series Forecasting*, KDD 2024, [arXiv:2406.09009](https://arxiv.org/abs/2406.09009). Defines
  "frequency bias" as a per-band amplitude deficit; flipping the band-power order in a synthetic
  corpus shows the error follows *energy*, not band index. Its synthetic target is effectively
  deterministic, so the deficit is a genuine fitting gap — but a statement about the optimisation
  *schedule*, while the remedy is architectural (presuming a floor). **vs. us:** we agree energy sets
  *how fast* a band is learned and add the missing axis — predictability sets the fixed point — plus a
  measure-zero failure the energy story cannot express.
- **SEMPO** — He, Yi, Ma, Zhang, Niu, Pang, [NeurIPS 2025],
  [arXiv:2510.19710](https://arxiv.org/abs/2510.19710). The cleanest definition in the set, "energy
  bias" `Energy[f]=|Z[f]|²`, with the deficit falling on low-energy components across low, mid, and
  high bands — band position explicitly orthogonal. **vs. us:** it reaches our axis independently,
  attributes it to self-attention rather than the data, and never probes a measure-zero input, so it
  cannot see a floor.
- **FreIE** — Sun, Ling, Zou, Kang, Zhang, [arXiv:2510.25800](https://arxiv.org/abs/2510.25800).
  Claims spectral bias is universal across mainstream forecasters, measured as per-band RMSE. **vs.
  us:** it imports the *function*-frequency claim and measures *signal*-frequency error, with no power
  or predictability control; on our probe the low-frequency framing fails because the pole is not a
  band effect.
- **Tuning frequency bias of state space models** — Yu, Lyu, Lim, Mahoney, Erichson, [ICLR 2025],
  [arXiv:2410.02035](https://arxiv.org/abs/2410.02035). The only paper here that measures the
  **function-frequency** object directly, an SSM transfer function, and shows a *floor* set by
  architecture and init that "conventional training does not alter". **vs. us:** closest on
  floor-vs-rate, but an analytic target fit on SSMs, not a patched TSFM on the frequency continuum.
- **Understanding transformers for time series (rank structure, flow-of-ranks, compressibility)** —
  Yu, Maddix, Han, Zhang, Ansari, Shchur, Faloutsos, Wilson, Mahoney, Wang,
  [arXiv:2510.03358](https://arxiv.org/abs/2510.03358). A **bandwidth (F4)** result on TSFM
  *embeddings*; no target, no bias claim. **vs. us:** the only TSFM paper analysing internal geometry,
  but it stops at rank and never connects geometry to a prediction failure.
- **Understanding the implicit biases of design choices for TSFMs** — Yu et al., same group,
  [arXiv:2510.19236](https://arxiv.org/abs/2510.19236). Nearest prior work (see §4): three bias
  classes — temporal, **periodicity**, geometric — with the periodicity bias controlled by the
  *alignment of patch size k with the recurrent motif*, argued through explicit aliasing/moiré.
  **vs. us:** their effect is a graded degradation on *mixtures*, attributed to attentional low-pass;
  they conclude the frequency bias is "not a guaranteed notion". We show the sharper complement: on
  the pure-tone lattice of integer cycles per patch the bias is a **pole**, its support is the patch
  divisors (the trained support), and its mechanism is readout-side.
- **Filter then Attend** — Dayag, Tran, Xin, [arXiv:2508.20206](https://arxiv.org/abs/2508.20206).
  Frames self-attention as a low-pass filter and prepends a learnable filter; F1 on synthetic and
  real data, though their own learned filters come out *high-pass* (§5.1.4). **vs. us:** the low-pass
  story predicts smooth degradation, which our r(6.0) = 0.006 next to r(5.9) = 0.60 falsifies.
- **FilterNet** — Yi, Fei, Zhang, He, Hao, Lian, Fan, [NeurIPS 2024],
  [arXiv:2411.01623](https://arxiv.org/abs/2411.01623). A learnable frequency-filter bank motivated
  by Transformer "vulnerability to high-frequency signals"; an engineering fix, not a measurement.
  **vs. us:** the vulnerable set is not "high frequencies" but the measure-zero lattice, so a filter
  bank is aimed at the wrong support.
- **FreEformer** — Yue, Liu, Ying, Xing, Guo, Shi, [IJCAI 2025],
  [arXiv:2501.13989](https://arxiv.org/abs/2501.13989), and **FAiT** — He, Liu, Gan, Lin, Cai, Liu,
  [arXiv:2606.01306](https://arxiv.org/abs/2606.01306). Attention in the DFT domain with an enhanced
  low-rank matrix; and a 2026 follow-up adding time-varying spectral modulation to correct the
  low-pass behaviour. **vs. us:** both are architectural, operate on real or mixed series rather than
  the discretisation lattice, and inherit the smooth low-pass framing ours contradicts.

---

## 2. Representation geometry and mechanistic analysis of transformers

The machinery we borrow to explain the pole was developed on language models; its TSFM applications
are still two papers.

**Linear and universal representations.**
- Park, Choe, Veitch, *The Linear Representation Hypothesis and the Geometry of Large Language
  Models*, [arXiv:2311.03658](https://arxiv.org/abs/2311.03658) — concepts encoded as linear
  directions with a causal inner product. **vs. us:** we use exactly this protocol (cosine of a
  recovered "carrier" against per-tone directions), on a TSFM's representation of frequency for the
  first time.
- Huh, Cheung, Wang, Isola, *The Platonic Representation Hypothesis*, [ICML 2024],
  [arXiv:2405.07987](https://arxiv.org/abs/2405.07987) — representations across models converge to a
  shared geometry. **vs. us:** our carrier is a *shared direction* in that spirit but a degenerate,
  init-generic axis *anti*-aligned with the trained task directions — a counter-example to
  convergence on the part of input space the models never learned to represent.

**Shared directions, vectors, steering.**
- Todd, Li, Sen Sharma, Mueller, Wallace, Bau, *Function Vectors in Large Language Models*,
  [ICLR 2024], [arXiv:2310.15213](https://arxiv.org/abs/2310.15213) — one compact vector carries a
  whole task. **vs. us:** the precedent for "a shared direction carries a behaviour"; ours has the
  opposite sign — a shared direction that *breaks* the behaviour and must be subtracted along a fixed
  axis to restore it.
- Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda, *Refusal in Language Models Is Mediated by
  a Single Direction*, [arXiv:2406.11717](https://arxiv.org/abs/2406.11717) — one residual-stream
  direction gates refusal. **vs. us:** the closest structural analogue to our carrier, but refusal is
  a trained semantic behaviour, whereas our carrier is init-generic and only *rescaled* by training.
- Turner et al., *Steering Language Models With Activation Engineering*,
  [arXiv:2308.10248](https://arxiv.org/abs/2308.10248), and Zou et al., *Representation Engineering*,
  [arXiv:2310.01405](https://arxiv.org/abs/2310.01405) — steering vectors are causally sufficient to
  change behaviour. **vs. us:** we adopt the protocol as *diagnosis* of a failure and quantify the
  switch as a proportional subtraction (~45% of the norm), not a gate.
- Engels, Michaud, Liao, Gurnee, Tegmark, *Not All Language Model Features Are One-Dimensionally
  Linear*, [ICML 2024], [arXiv:2405.14860](https://arxiv.org/abs/2405.14860) — some features are
  multi-dimensional subspaces. **vs. us:** a caveat on our own method; our carrier is a single
  dominant PC (94% PC1 share), and this is the reason to verify that one dimension is not hiding a
  subspace.

**Residual stream, readout, feed-forward layers.**
- Elhage, Nanda, Olsson, Henighan, Joseph, Mann, Askell, Bai, Chen, Conerly, et al., *A Mathematical
  Framework for Transformer Circuits*, Transformer Circuits Thread 2021,
  [link](https://transformer-circuits.pub/2021/framework/index.html) — the residual-stream view and
  read/write decomposition of sublayers. **vs. us:** we use this decomposition literally; the failure
  is a readout-side angular mismatch with the tone information present at every layer.
- Olsson, Elhage, Nanda, Joseph, DasSarma, Henighan, et al., *In-context Learning and Induction
  Heads*, Transformer Circuits Thread 2022,
  [link](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) —
  attention over repeated patterns implements a copy circuit. **vs. us:** our position-invariance
  result is the limiting case — on the degenerate slice every value token is bit-identical, attention
  is count-invariant, and the stack collapses to a single-patch function.
- Geva, Schuster, Berant, Levy, *Transformer Feed-Forward Layers Are Key-Value Memories*, EMNLP 2021,
  [arXiv:2012.14913](https://arxiv.org/abs/2012.14913) — the FFN is the model's content store.
  **vs. us:** the precedent for locating our "carrier tax" in the last block's FFN; we add that the
  retrieved direction is mostly content-blind and proportional, hence a tax on all inputs rather than
  a selector.
- Belrose, Ostrovsky, McKinney, Furman, Smith, Halawi, Biderman, Steinhardt, *Eliciting Latent
  Predictions from Transformers with the Tuned Lens*, [arXiv:2303.08112](https://arxiv.org/abs/2303.08112)
  — layer-by-layer decoding of the residual stream. **vs. us:** the analogue of our linear recovery
  at every depth, which shows the tone is *not* lost mid-stack and pushes the explanation to the
  readout.
- Shai, Marzen, Teixeira, Oldenziel, Riechers, *Transformers Represent Belief State Geometry in their
  Residual Stream*, [NeurIPS 2024], [arXiv:2405.15943](https://arxiv.org/abs/2405.15943) — residual
  geometry carries a predictive-state object tied to the data. **vs. us:** the strongest evidence
  that geometry tracks data structure; our carrier is the degenerate object the data gives when the
  predictive state is trivial.
- Nanda, Chan, Lieberum, Smith, Steinhardt, *Progress Measures for Grokking via Mechanistic
  Interpretability*, [ICLR 2023], [arXiv:2301.05217](https://arxiv.org/abs/2301.05217) — a circuit's
  growth tracked through training. **vs. us:** the template for "the circuit exists before it
  dominates"; our rock-vs-carving is its TSFM-sized version, as an endpoint comparison.

**Iterative-map / dynamics views.**
- von Oswald, Niklasson, Randazzo, Sacramento, Mordvintsev, Zhmoginov, Vladymyrov, *Transformers
  Learn In-context by Gradient Descent*, [arXiv:2212.07677](https://arxiv.org/abs/2212.07677), and
  Fein-Ashley, *Flowing Through Layers: A Continuous Dynamical Systems Perspective on Transformers*,
  [arXiv:2502.05656](https://arxiv.org/abs/2502.05656). A layer implements an optimiser step / a
  forward-Euler step of a mostly contractive ODE. **vs. us:** language for reading the stack as an
  iterated map; our position-invariance argument is about what that map does at a fixed point, and
  the measured proportional subtraction is consistent with contraction along one axis.

**TSFM-specific representation studies.**
- Wiliński, Goswami, Potosnak, Żukowska, Dubrawski, *Exploring Representations and Interventions in
  Time Series Foundation Models*, [ICML 2025],
  [arXiv:2409.12915](https://arxiv.org/abs/2409.12915). Finds block-like layer redundancy and shows
  latent-space steering can *add* periodicity or trend. **vs. us:** the nearest TSFM analogue of our
  direction analysis and the clearest evidence that periodicity is a steerable direction — but it
  creates structure on ordinary inputs, does not diagnose a failure, and never compares trained with
  random init.
- Chemeris, Jin, Balestriero, *Aionoscope: Debugging Latent-State Accessibility in Time-Series
  Representations*, [arXiv:2607.00956](https://arxiv.org/abs/2607.00956). Frozen representations
  expose component presence but much less dense state (phase, amplitude, frequency). **vs. us:** it
  makes the general under-reporting point; we specialise it to a measure-zero slice, show the state
  *is* linearly recoverable, and locate the failure in routing, not accessibility.

---

## 3. Benchmark blindness, out-of-distribution, and coverage

- **GIFT-Eval** — Aksu, Woo, Liu, Liu, Liu, Savarese, Xiong, Sahoo, *A Benchmark for General Time
  Series Forecasting Model Evaluation*, [NeurIPS 2024 workshop],
  [arXiv:2410.10393](https://arxiv.org/abs/2410.10393). The reference zero-shot TSFM benchmark
  (144k+ series, seven domains, rolling origin). **vs. us:** coverage is measured in domains and
  frequency mass; a measure-zero lattice of the model's own discretisation has probability zero under
  every split it defines, so our pole is invisible by construction.
- **Time-MoE** — Shi, Wang, Nie, Li, Ye, Wen, Jin, [ICLR 2025],
  [arXiv:2409.16040](https://arxiv.org/abs/2409.16040). Billion-scale MoE TSFM, emblem of the
  scale-and-benchmark era. **vs. us:** we do not dispute its numbers; an accuracy-first protocol over
  sampled series cannot certify behaviour on a codimension-one set of inputs.
- **Rethinking Evaluation in the Era of TSFMs: (Un)known Information Leakage Challenges** — Meyer,
  Kaltenpoth, Zalipski, Müller, [arXiv:2510.13654](https://arxiv.org/abs/2510.13654). Documents
  train/test and temporal overlap in TSFM benchmarking. **vs. us:** leakage makes benchmarks
  *optimistic*; the lattice makes them *blind* — independent arguments that benchmark numbers are not
  evidence of robustness to unmodelled input space.
- **Are TSFMs Deployment-Ready? Adversarial Robustness Across Domains** — Zhang, Zhang, Zheng, Wen,
  Li, Bian, [arXiv:2505.19397](https://arxiv.org/abs/2505.19397). White/black-box attacks on six
  TSFMs under normalised, sparsity-aware budgets. **vs. us:** adversarial work perturbs *dense*
  inputs within a budget; our weak spot needs no perturbation and no attacker — it is a property of
  the unperturbed input's frequency relative to the patch, a structured, model-specific family.
- **Beyond Accuracy: Are TSFMs Well-Calibrated?** — Adler, Chang, Draxler, Abdi, Smyth,
  [arXiv:2510.16060](https://arxiv.org/abs/2510.16060). Calibration as a deployment axis. **vs. us:**
  on the lattice the model does not know it is wrong — the output is a confident, deterministic
  misrouting — a failure calibration cannot detect.
- **Are Transformers Effective for Time Series Forecasting?** — Zeng, Chen, Zhang, Xu, AAAI 2023,
  [arXiv:2205.13504](https://arxiv.org/abs/2205.13504). The DLinear sanity check. **vs. us:** the
  ancestor of our "repeat the last patch" baseline; on the lattice the trivial baseline is not merely
  competitive but *exact*, while a 200M-parameter TSFM scores r ≈ 0.006.

**Models and corpora we probe** (cited for checkpoints/pretraining data): Chronos — Ansari, Stella,
Turkmen, Zhang, Mercado, Shen, Shchur, Rangapuram, et al.,
[arXiv:2403.07815](https://arxiv.org/abs/2403.07815); TimesFM — Das, Kong, Sen, Zhou,
[arXiv:2310.10688](https://arxiv.org/abs/2310.10688); Moirai — Woo, Liu, Kumar, Xiong, Savarese,
Sahoo, [arXiv:2402.02592](https://arxiv.org/abs/2402.02592); MOMENT — Goswami, Szafer, Choudhry, Cai,
Li, Dubrawski, [ICML 2024], [arXiv:2402.03885](https://arxiv.org/abs/2402.03885); PatchTST — Nie,
Nguyen, Sinthong, Kalagnanam, [ICLR 2023],
[arXiv:2211.14730](https://arxiv.org/abs/2211.14730). **Chronos-Bolt has no accompanying paper** — it
is a model release and must be cited as one; its patch size (16) is why its surviving set {2, 4, 8}
differs from TimesFM's {1, 2, 4, 8}, i.e. the lattice is model-specific. The general subpopulation-
shift / worst-group toolkit has no established time-series analogue — the gap our coverage proposal
targets.

---

## 4. Aliasing and discretisation in TSFMs

- **Yu et al., [arXiv:2510.19236](https://arxiv.org/abs/2510.19236)** (also §1). The field's only
  direct hit on our phenomenon: on `sin(8t) + sin(117t)` a Chronos-Bolt model with k = 16 fails to
  preserve the high-frequency content, but on `sin(8t) + sin(128t)` — a *higher* frequency — it does
  well, because 128 is an integer multiple of 8, so the high-frequency content is identical in every
  low-frequency motif (their TV-screen moiré analogy). They conclude the frequency bias is "not a
  guaranteed notion". **vs. us:** they show integer alignment *between two signal frequencies* removes
  mixture-induced aliasing; we show integer cycles *per patch* defines the support of a much sharper,
  measure-zero failure on a single tone, that the surviving points are the architecture's patch
  divisors, and that the mechanism is a readout-side carrier rather than attentional low-pass.
- **Patch-size ablations.** PatchTST (Nie et al., [ICLR 2023],
  [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)) varies patch length/stride and reports
  accuracy; *Multi-resolution Time-Series Transformer* (Zhang, Ma, Pal, Zhang, Coates,
  [arXiv:2311.04147](https://arxiv.org/abs/2311.04147)) states the mechanism directly — "the patch
  size controls the ability of transformers to learn the temporal patterns at different frequencies".
  **vs. us:** both treat patch size as a knob shifting a *smooth* frequency response; neither notices
  the effect is concentrated on a lattice, nor that the surviving set is the divisor set.
- **Classical discretisation** (Nyquist–Shannon, sampling moiré) predicts the *possibility* of lattice
  artefacts but says nothing about a *learned* model; no TSFM paper tests spectral preservation as a
  function of cycles-per-patch rather than cycles-per-context. That test is our phenomenon.

---

## 5. Untrained and random-init network geometry (the rock-versus-carving line)

Our claim: the carrier's *existence and geometry* are init-generic, its *dominance and routing* are
trained. Standard in deep-learning theory, never applied to a deployed TSFM failure.

- **Zhong & Andreas**, *Algorithmic Capabilities of Random Transformers*,
  [arXiv:2410.04368](https://arxiv.org/abs/2410.04368) — random transformers with only embeddings
  trained already implement substantial algorithms. **vs. us:** the strongest precedent for
  init-generic structure; we add a specific *geometric* object (a shared drift direction) that is
  generic across seeds yet only becomes dominant after training.
- **Jacot, Gabriel, Hongler**, *Neural Tangent Kernel*, [NeurIPS 2018],
  [arXiv:1806.07572](https://arxiv.org/abs/1806.07572), and **Chizat, Oyallon, Bach**, *On Lazy
  Training*, [NeurIPS 2019], [arXiv:1812.07956](https://arxiv.org/abs/1812.07956) — in the
  kernel/lazy regime features are frozen at init, outside it they move. **vs. us:** the cleanest
  statement of the dichotomy, but as a whole-network regime; our evidence is that one axis is in the
  lazy regime (rescaled) while the content-specific carving is not.
- **Schoenholz, Gilmer, Ganguli, Sohl-Dickstein**, *Deep Information Propagation*,
  [arXiv:1611.01232](https://arxiv.org/abs/1611.01232), and **Poole, Lahiri, Raghu, Sohl-Dickstein,
  Ganguli**, *Exponential Expressivity Through Transient Chaos*, [NeurIPS 2016],
  [arXiv:1606.05340](https://arxiv.org/abs/1606.05340) — random deep nets have an init-determined
  geometry with correlations that decay or explode along depth. **vs. us:** explains why an untrained
  stack would already possess a shared direction; our measurement is the practical endpoint
  comparison.
- **Yang & Hu**, *Feature Learning in Infinite-Width Neural Networks* (μP), [ICML 2021],
  [arXiv:2011.14522](https://arxiv.org/abs/2011.14522) — parameterisation decides whether features
  move or stay near init. **vs. us:** our ~94% PC1 share says training applied one large rescale to
  an init-generic direction — the signature of a network not in the feature-learning regime along
  that axis.
- **Nakkiran, Neyshabur, Sedghi**, *The Deep Bootstrap Framework*, [ICLR 2021],
  [arXiv:2010.08127](https://arxiv.org/abs/2010.08127) — real-network behaviour against an idealised
  kernel endpoint. **vs. us:** our rock-vs-carving comparison is an endpoint comparison in the same
  spirit, which is also its honest limitation, so we frame it as such.
- **Ding, Guo, Michaud, Liu, Tegmark**, *Survival of the Fittest Representation*,
  [arXiv:2405.17420](https://arxiv.org/abs/2405.17420) — competing representation geometries are
  selected by training. **vs. us:** a precedent for "many init-generic structures compete and training
  picks the winner" — our amplification claim.

---

## The Shape of Addition — the granularity benchmark we adopt

[arXiv:2606.03645](https://arxiv.org/html/2606.03645v1) (ICML 2026), *The Shape of Addition*,
RL-MIND et al. The closest methodological template for our mechanism section, and the paper we
hold our granularity against.

**What it does, move by move.** (1) Task choice: multi-operand addition — trivially algorithmic,
systematically failed by LLMs with off-by-one errors (our pure-tone copy: trivially optimal
baseline, systematically failed). (2) The paradox observation: lightweight probes decode the
ground truth from the *failing* model's residual stream — "the model internally encodes the
correct information, yet fails to output it" (our ring/value survives: the radius never
collapses, the readout is mis-fed). (3) Geometry: UMAP reveals Iso-Raw-Sum Trajectories —
continuous fibers of constant raw sum threading through digit basins (our band rings / readout
planes). (4) **The key move — an analytically task-derived latent**: the Carry Potential
Φ = Σ r_{p+j}/10^j is defined from the *task's own mathematics*, then the network's geometry is
shown to be organized by it (smooth Φ-gradient along the fibers). Our analogue is already in
place: the phase coordinate (Fourier basis) and the readout plane R_b (head weights) are both
analytically defined. (5) **A quantitative falsifiable prediction**: Φ + Gaussian noise → floor
quantization ⇒ a periodic *bathtub* error-rate curve; fitted to data with R² = 0.80, extracting
σ ≈ 0.05. This is the move we lack and are adopting: a fitted quantitative error model over the
geometry. (6) Causal steering with a differential threshold: steering along the anchor-centroid
direction flips *boundary-adjacent* states at smaller perturbation than deep-basin states
(α ≈ 0.1–0.3 vs 0.5) — the continuous direction governs the decision (our plane re-embedding
intervention, plus a dose-response variant); and an inference-time dual-stream consistency check
that corrects errors — "causal validation of the geometry rather than a performance boost"
(our re-embedding-into-R_5 rescue).

**Its explicit limitations (and why they matter to us).** Their own conclusion: "our current
evidence still combines UMAP visualization and probe-based decoding **rather than a full
circuit-level localization** … and our empirical focus remains mainly on addition." No
component-level mechanism, no explanation of how training produced the geometry (they gesture at
attention dilution / superposition precision) — and it was accepted. **Verdict for our scope:
we do not need circuit-level localization or a training-generation mechanism for the paper.**
Our evidence (per-layer traces, head-plane inversion from weights, same-input causal
interventions, LOBO) already matches or exceeds their granularity; our SimTFM diet experiments
already go further than they do on the generation side.

**The structural mapping** (one sentence each): their "internally correct but mis-output" = our
"ring survives, readout mis-fed"; IRST fibers = band rings; digit anchors = R_b planes; Carry
Potential = phase coordinate + plane routing; geometric slippage = trajectory missing R_b;
bathtub = our graded r-vs-alignment axis; steering = plane re-embedding; dual-stream correction
= re-embedding rescue. Same story shape — *continuous internal representation is right, the
discrete output step fails* — they study the output-side quantization, we study the input-side
transport. Complementary, not conflicting; and our support-gap structure (degenerate slices
outside the training support) is the transport-side counterpart of their quantization-boundary
noise.

**What we borrow:** (a) the task-derived latent as the backbone of the analysis (already have);
(b) one quantitative prediction with a fit and an R² — our candidate: r(b) = f(plane alignment
to R_b, in-plane angular fidelity) across 17 bands; (c) the differential-threshold steering test
(partials should flip at smaller intervention dose than deep nulls); (d) the honest-limitations
paragraph format, scoping out circuit-level localization explicitly.

---

## What the literature is missing


Read together, the groups leave a specific gap rather than a general "nobody studied frequency bias"
claim: the frequency literature measures the wrong object (F6 while claiming F1 and citing F2); the
aliasing literature that comes closest treats lattice effects as graded mixture artefacts; the
mechanistic toolkit that could explain a failure has reached TSFMs only twice and never to diagnose
one; and benchmarks measure coverage in frequency mass, where our failure has measure zero. Our
contribution is the intersection: a **measure-zero, model-specific pole** on the input-frequency
continuum, measured against an exactly-optimal baseline, explained by the representation geometry of
an untrained slice, and decomposed into an init-generic seed and a trained amplification.

- **Signal frequency and function frequency are never separated, and no per-band work controls
  conditional predictability.** Every forecasting paper surveyed varies, at most, band power; none
  varies whether a band's future is determined by its past. Without that control, a learned *rate*
  and an architectural *floor* produce identical per-band deficits. Our probe is a signal on which
  shrinking is simply wrong, so the deficit we report is a floor.
- **Patch-lattice effects are known only as a graded mixture phenomenon.** The closest result treats
  the effect as one continuous design knob and explicitly declines to call the bias guaranteed. No
  work maps the *support* of the failure, shows the surviving set equals the patch divisors (and so
  follows the model's own patch size), or reports a catastrophic collapse rather than a degradation.
- **Mechanistic analysis has barely reached TSFMs, and never to diagnose a failure.** The LLM toolkit
  supplies precedent for a shared direction, a count-invariant collapse, a readout-side mismatch, and
  an FFN "tax", but on TSFMs there are only representation-pruning/steering and latent-state-
  accessibility studies, neither of which traces a failure to an init-generic carrier or separates
  init from training.
- **Benchmarks measure coverage in frequency mass, not on the discretisation lattice.** GIFT-Eval and
  its peers sample the continuum and report domain/horizon coverage; leakage and adversarial studies
  vary density and budget. None reports coverage of the lattice (integer cycles per patch) or of the
  trained support on it, so a measure-zero failure set is invisible to all of them.
- **The init-generic-versus-trained decomposition is standard in theory but absent at deployment.**
  Kernel/lazy-training theory and random-transformer results establish that substantial structure
  exists at init, and representation-selection studies show training chooses among init-generic
  geometries — but no deployed TSFM failure has been decomposed this way, and the theory line has no
  end-to-end case where an init-generic direction is amplified by pretraining into a confident,
  content-routing behaviour that makes a 200M-parameter model lose to "repeat the last patch".

---

## Appendix — metadata check against the existing audit

All thirteen identifiers in the parent project's literature audit re-resolved against the arXiv API to
the titles, author lists, and periods recorded there. **No further misattributions remain** beyond the
two the audit had already corrected (the two Annan-Yu first-author papers `2510.03358` / `2510.19236`,
and the Basri NeurIPS-2019 `1906.00425` vs. ICML-2020 `2003.04560` title/ID confusion). Three notes:

1. **SEMPO `2510.19710` is confirmed NeurIPS 2025** (arXiv comment: "Accepted by NeurIPS 2025"); the
   audit had flagged this venue as unverified, so it can now be cited by venue.
2. **Yu et al. `2410.02035` is ICLR 2025** (confirmed via dblp and the OpenReview camera record); the
   audit's venue claim is correct.
3. **Two citation-practice corrections.** `1907.10599` (Yang & Salman) is officially titled *A
   Fine-Grained Spectral Perspective on Neural Networks* — "simplicity bias" is the claim, not the
   title. And **Chronos-Bolt has no paper**; it is a model release and must not be cited as an arXiv
   work (a reference manager that supplies a plausible-looking id is wrong).

The audit's four substantive findings — nobody controls per-band conditional predictability; the
classical set cannot separate prior from conditional mean; the forecasting set measures against an
idealised reference; and the "empty cell" is empty because no one measures against a conditional-mean
reference — all survive this pass and are extended, not revised, by groups 3–5 above.
