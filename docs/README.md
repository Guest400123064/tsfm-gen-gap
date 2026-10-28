# Docs index and status

Top-level summary of the `tsfm-gen-gap` repository (working paper, double-blind; target
AI4TS @ AAAI-27, submissions due 2026-11-20).

## What this repository is

- **Paper skeleton**: `../README.md` — the working-paper skeleton for the single question:
  *do TSFMs fail on a pure tone because they memorize, or because a rule-like mechanism has an
  unpinned token→readout mapping?*
- **Experiment design**: `../.agents/PLAN.md` — the contracts, controls, alternative explanations, and
  priorities. The causal work is the toy model; FM results motivate and replicate.
- **Related work**: `related_work_draft.md` — the literature survey (frequency bias, aliasing,
  mechanistic interpretability, Shape of Addition). It predates the scope change and is being
  pruned to what the paper actually cites.
- **Tooling review**: `interp_tools_review.md` — which interpretability tools we borrow and
  which we skip.

## Current status (2026-10-27)

**Scope change.** The paper is no longer a broad frequency-bias synthesis. It answers one
question: is the pure-tone failure evidence of memorization? The current evidence says no in
the lookup-table sense: the model learns a 2-D phase ring and a phase-advancement operation,
and the failure is downstream, in the token→readout transport/gain.

**Established**: the phenomenon (razor-thin lattice failures; off-grid success), the ring
representation at every band, the rank-2 readout plane `R_b`, the trajectory-conditional
transport, the alignment–retention law, the FM causal anchors, and the toy diet causality.

**Open**: the ultimate cause of the unpinned mapping (data diet vs optimization/capacity/head/
depth/patch size); the nonlinear-head toy and whether it reproduces the razor; the cross-model
census (TimesFM, Chronos-Bolt, Timestral, Toto, TimeFM); learning dynamics.

**Explicit non-claim**: no distance-based novelty metric. The causal evidence is
interventional, not a similarity measure.

## Conventions

- Experiment reports and the journal are in English; discussion with the author in Chinese.
- The FM-side raw results and the running lab journal live in the parent project
  (`tsfm-freq-bias/experiments/`); this repository holds the paper assets and the rewritten
  controlled-model harness.
- Commits are made with the anonymous identity (`tsfm-gen-gap
  <anonymous@example.invalid>`) while the paper is under review.
