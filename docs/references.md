# References

★ = core citation used in `README.md` to position the paper. Links go to arXiv or the
official model card/repo.

## TSFMs, benchmarks, and evaluation

- ★ **2310.10688** Das, Kong, Sen, Zhou. *A decoder-only foundation model for time-series
  forecasting.* [arXiv](https://arxiv.org/abs/2310.10688). TimesFM.
- ★ **2403.07815** Ansari, Stella, Turkmen, Zhang, et al. *Chronos: Learning the language
  of time series.* [arXiv](https://arxiv.org/abs/2403.07815).
- ★ **2610.37585** Petralia, Gavaudan, Joosen, Goffinet, et al. *Timestral.*
  [arXiv](https://arxiv.org/abs/2610.37585). Technical report.
- **2402.02592** Woo, Liu, Kumar, Xiong, et al. *Unified training of universal time series
  forecasting transformers.* [arXiv](https://arxiv.org/abs/2402.02592). Moirai.
- ★ **2410.10393** Aksu, Woo, Liu, Liu, et al. *GIFT-Eval: A benchmark for general time
  series forecasting model evaluation.* [arXiv](https://arxiv.org/abs/2410.10393).
- ★ **2509.26468** Shchur, Ansari, Turkmen, Stella, et al. *fev-bench: A realistic
  benchmark for time series forecasting.* [arXiv](https://arxiv.org/abs/2509.26468).
  NeurIPS 2026 Evaluations & Datasets Track.
- ★ **2606.18367** Wang, Sun, Kong, Gao, et al. *Do time series foundation model
  benchmarks hide regime-dependent failures? Evidence from traffic speed forecasting.*
  [arXiv](https://arxiv.org/abs/2606.18367). ICML 2026 workshop.
- ★ **2410.12360** Yao, Yang, Jiang, Liang, et al. *Towards neural scaling laws for time
  series foundation models.* [arXiv](https://arxiv.org/abs/2410.12360). ICLR 2025.
- ★ **2510.13654** Meyer, Kaltenpoth, Zalipski, Müller. *Rethinking evaluation in the era
  of time series foundation models: (Un)known information leakage challenges.*
  [arXiv](https://arxiv.org/abs/2510.13654).
- ★ **2505.19397** Zhang, Zhang, Zheng, Wen, et al. *Are time-series foundation models
  deployment-ready? A systematic study of adversarial robustness across domains.*
  [arXiv](https://arxiv.org/abs/2505.19397).
- ★ **2510.16060** Adler, Chang, Draxler, Abdi, Smyth. *Beyond accuracy: Are time series
  foundation models well-calibrated?* [arXiv](https://arxiv.org/abs/2510.16060). ICLR
  2026.
- **2505.11349** Zhang, Gilpin. *Context parroting: A simple but tough-to-beat baseline
  for foundation models in scientific machine learning.*
  [arXiv](https://arxiv.org/abs/2505.11349). ICLR 2026.
- **2608.15767** Steinhauser. *TinyCast: Probabilistic zero-shot forecasting with
  computed periodicity.* [arXiv](https://arxiv.org/abs/2608.15767).
- **2602.17634** Fu, Li, Papaioannou, Kim. *Reverso: Efficient time series foundation
  models for zero-shot forecasting.* [arXiv](https://arxiv.org/abs/2602.17634).
- **Model cards**: [TimesFM
  2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch),
  [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-base),
  [Timestral-209M](https://huggingface.co/mistralai/Timestral-209M).
- **Code**: [google-research/timesfm](https://github.com/google-research/timesfm),
  [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting),
  [mistralai/timestral](https://github.com/mistralai/timestral).

## Synthetic periodic and simple-function studies

- ★ **2501.00889** Datta Gupta. *Evaluating time series foundation models on noisy
  periodic time series.* [arXiv](https://arxiv.org/abs/2501.00889).
- ★ **2510.00742** Karaouli, Coquenet, Fromont, Mermillod, Reyboz. *How foundational are
  foundation models for time series forecasting?*
  [arXiv](https://arxiv.org/abs/2510.00742). NeurIPS 2025 BERT2S workshop.
- ★ **2610.02058** Ghoroghchian, Zhang, Han, Labach, et al. *Foundations without
  fundamentals: Zero-shot blind spots in time series FMs.*
  [arXiv](https://arxiv.org/abs/2610.02058).
- ★ **2511.05619** Wang, Ennadir, Pertoft, Zarzar Gandler, et al. *Frequency matters:
  When time series foundation models fail under spectral shift.*
  [arXiv](https://arxiv.org/abs/2511.05619). NeurIPS 2025 BERT2S workshop.
- ★ **2409.10840** Potosnak, Challu, Goswami, Wiliński, et al. *Implicit reasoning in
  deep time series forecasting.* [arXiv](https://arxiv.org/abs/2409.10840).
- ★ **2502.06037** Potosnak, Challu, Goswami, Olivares, et al. *Investigating
  compositional reasoning in time series foundation models.*
  [arXiv](https://arxiv.org/abs/2502.06037).
- **2608.14106** Wan, Ma, Zhu, Liu, et al. *Forecast collapse in time-series foundation
  models.* [arXiv](https://arxiv.org/abs/2608.14106).

## Patch lattice and design choices

- ★ **2510.19236** Yu, Maddix, Han, Zhang, et al. *Understanding the implicit biases of
  design choices for time series foundation models.*
  [arXiv](https://arxiv.org/abs/2510.19236).
- ★ **TimesFM 2.5 model card**: input patch 32, output patch 128, context 16,384. The
  original Das et al. paper describes TimesFM 1.0, not these 2.5 settings.
- ★ **Model cards** for Chronos-Bolt (input 16, output 64) and Timestral (input 32,
  output 1,024, context 32,768). See above.

## Internal geometry and interpretability of TSFMs

- ★ **2609.34316** Yang, Dong, Han, Srivastava. *Dynamical parameters: An
  interpretability framework for time-series foundation models.*
  [arXiv](https://arxiv.org/abs/2609.34316).
- ★ **2511.15324** Pandey, Neog, Jajoo. *On the internal semantics of time-series
  foundation models.* [arXiv](https://arxiv.org/abs/2511.15324).
- ★ **2602.01605** Bao, Vattikuti, Lai, Gilpin. *Universal redundancies in time series
  foundation models.* [arXiv](https://arxiv.org/abs/2602.01605).
- ★ **2607.00956** Chemeris, Jin, Balestriero. *Aionoscope: Debugging latent-state
  accessibility in time-series representations.* [arXiv](https://arxiv.org/abs/2607.00956).
  KDD MILETS 2026.
- **2605.06361** Pagani, Cominelli, Han, Dong, et al. *Preliminary insights in Chronos
  frequency data understanding and reconstruction.*
  [arXiv](https://arxiv.org/abs/2605.06361).
- **2603.10071** Mishra. *Dissecting Chronos: Sparse autoencoders reveal causal feature
  hierarchies in time series foundation models.* [arXiv](https://arxiv.org/abs/2603.10071).
  ICLR 2026 TSALM workshop.
- **2605.05151** Yıldırım. *Superposition is not necessary: A mechanistic interpretability
  analysis of transformer representations for time series forecasting.*
  [arXiv](https://arxiv.org/abs/2605.05151).
- **2604.16428** Choi, Shook, Dubrawski. *Non-stationarity in the embedding space of time
  series foundation models.* [arXiv](https://arxiv.org/abs/2604.16428).
- **2409.12915** Wiliński, Goswami, Potosnak, Żukowska, Dubrawski. *Exploring
  representations and interventions in time series foundation models.*
  [arXiv](https://arxiv.org/abs/2409.12915). ICML 2025.

## Function-class generalization, ICL, and theory

- ★ **2208.01066** Garg, Tsipras, Liang, Valiant. *What can transformers learn
  in-context? A case study of simple function classes.*
  [arXiv](https://arxiv.org/abs/2208.01066).
- ★ **2310.16028** Zhou, Bradley, Littwin, Razin, et al. *What algorithms can
  transformers learn? A study in length generalization.*
  [arXiv](https://arxiv.org/abs/2310.16028).
- ★ **2301.05217** Nanda, Chan, Lieberum, Smith, Steinhardt. *Progress measures for
  grokking via mechanistic interpretability.* [arXiv](https://arxiv.org/abs/2301.05217).
  ICLR 2023.
- **2212.07677** von Oswald, Niklasson, Randazzo, Sacramento, et al. *Transformers learn
  in-context by gradient descent.* [arXiv](https://arxiv.org/abs/2212.07677).
- **2505.14808** Kwon, Xu, Yaras, Balzano, et al. *Out-of-distribution generalization of
  in-context learning: A low-dimensional subspace perspective.*
  [arXiv](https://arxiv.org/abs/2505.14808). AISTATS 2026.
- **2510.09776** Zhou, Wang, Goel, Zhang. *Why do transformers fail to forecast time
  series in-context?* [arXiv](https://arxiv.org/abs/2510.09776).
- ★ **2606.03645** Wen, Zhu, Huang, Li, et al. *The Shape of Addition: Geometric
  structures of arithmetic in large language models.*
  [arXiv](https://arxiv.org/abs/2606.03645). ICML 2026.
- ★ **2302.11055** Abbe, Boix-Adserà, Misiakiewicz. *SGD learning on neural networks:
  Leap complexity and saddle-to-saddle dynamics.* [arXiv](https://arxiv.org/abs/2302.11055).
- **2311.03658** Park, Choe, Veitch. *The linear representation hypothesis and the
  geometry of large language models.* [arXiv](https://arxiv.org/abs/2311.03658). ICML
  2024.
- **Takens.** *Detecting strange attractors in turbulence.* 1981. Classical; cite only as
  a sufficiency remark, not as a mechanism for the model.

## Probing methodology

- ★ **2102.12452** Belinkov. *Probing classifiers: Promises, shortcomings, and advances.*
  [arXiv](https://arxiv.org/abs/2102.12452). Computational Linguistics.
- ★ **1909.03368** Hewitt, Liang. *Designing and interpreting probes with control tasks.*
  [arXiv](https://arxiv.org/abs/1909.03368). EMNLP 2019.
- ★ **2004.03061** Pimentel, Valvoda, Hall Maudslay, Zmigrod, et al.
  *Information-theoretic probing for linguistic structure.*
  [arXiv](https://arxiv.org/abs/2004.03061). ACL 2020.
- ★ **2003.12298** Voita, Titov. *Information-theoretic probing with minimum description
  length.* [arXiv](https://arxiv.org/abs/2003.12298). ACL 2020.
- ★ **2006.00995** Elazar, Ravfogel, Jacovi, Goldberg. *Amnesic probing: Behavioral
  explanation with amnesic counterfactuals.* [arXiv](https://arxiv.org/abs/2006.00995).
  TACL.
- ★ **2510.09794** Huang, Chang. *Causality ≠ decodability, and vice versa: Lessons from
  interpreting counting ViTs.* [arXiv](https://arxiv.org/abs/2510.09794).
- ★ **2609.01048** Xun. *Lagged coupling: Internal representations become readable before
  they become causal.* [arXiv](https://arxiv.org/abs/2609.01048).
- ★ **2407.13765** Jin, Rinard. *Latent causal probing: A formal perspective on probing
  with causal models of data.* [arXiv](https://arxiv.org/abs/2407.13765). COLM 2024.
- ★ **2609.02893** Yoo, Skapars. *Probe generalization as subspace selection for OOD
  deception detection.* [arXiv](https://arxiv.org/abs/2609.02893).
- ★ **2605.18537** Modell. *Probing for representation manifolds in superposition.*
  [arXiv](https://arxiv.org/abs/2605.18537).
- **2104.05807** Ferreira, Rozanova, Thayaparan, Valentino, et al. *Does my
  representation capture X? Probe-Ably.* [arXiv](https://arxiv.org/abs/2104.05807). ACL
  2021 demo.
- **2009.07364** Zhu, Rudzicz. *An information theoretic view on selecting linguistic
  probes.* [arXiv](https://arxiv.org/abs/2009.07364). EMNLP 2020.
