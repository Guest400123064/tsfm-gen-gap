"""Pretrained-model loaders and per-layer state collection.

TODO(port): load/forecast wrappers for TimesFM 2.5 and Chronos-Bolt; per-layer
state capture (tokenizer / transformer blocks / head); splicing states through a
single block (used for the block-20 response-field experiments); the
differentiable decode prefill (running-stat revin). Port from the parent
project's experiments/13_pretrained machinery, then simplify.
"""
