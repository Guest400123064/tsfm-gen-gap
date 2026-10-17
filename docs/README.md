# Docs index and status

Top-level summary of the `tsfm-event-horizon` repository (working paper, double-blind;
target AI4TS @ AAAI-27, submissions due 2026-11-20).

## What this repository is

- **Paper skeleton**: `../README.md` — the working-paper skeleton: the story in one paragraph,
  then the observation → question → representation → readout → transport → failure axes →
  causal anchors → scope → open gaps, plus the roadmap.
- **Related work**: `related_work_draft.md` — the literature survey: the frequency-bias /
  aliasing / mechanistic groups, the "what the literature is missing" synthesis, and the
  Shape-of-Addition granularity benchmark with the structural mapping to our story.
- **Tooling review**: `interp_tools_review.md` — which interpretability tools exist, which we
  borrow (EAP-style pre-screening, IOI patching protocol, Elhage path view, DAS as optional),
  and which we deliberately skip (SAEs, external libraries).

## Current status (2026-10-16)

**Mechanism: converged to a stable chain.** Pure tones are encoded as 2-D rings (one plane per
band) surviving the whole stack; the head reads one weight-derivable plane R_b per band; the
transport is trajectory-conditional (per-band clean linear isomorphisms, no shared map); the
failure is a support gap with four graded axes (routing / in-plane map / readout convention /
amplitude), quantitatively located (R² = 0.891) and causally anchored (re-embedding rescue,
knockout, coherent-vs-incoherent perturbation, dose-response).

**Open**: G1 block-level localization, G2 gate census, G3 SimTFM training closure,
G4 advancement decomposition, G5 mixtures in the new vocabulary. In-flight: readout-plane
continuity (weight-only), off-grid census, P₂₀→R_b convention rotation.

**Writing**: not started at paragraph level; the skeleton in `../README.md` is the outline.

## Conventions

- Experiment reports and the journal are in English; discussion with the author in Chinese.
- The FM-side analysis and its journal live in the parent project
  (`tsfm-freq-bias/experiments/16_fm_census/`); this repository holds the paper assets and the
  controlled-model harness.
- Commits are made with the anonymous identity (`tsfm-event-horizon
  <anonymous@example.invalid>`) while the paper is under review.
