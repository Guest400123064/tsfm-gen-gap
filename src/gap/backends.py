"""Pretrained forecasters and TimesFM state capture."""

from __future__ import annotations

import numpy as np
import torch

TIMESFM_ID = "google/timesfm-2.5-200m-pytorch"
BOLT_ID = "amazon/chronos-bolt-base"
TIMESTRAL_ID = "mistralai/Timestral-209M"

MODEL_IDS = {
    "timesfm": TIMESFM_ID,
    "bolt": BOLT_ID,
    "timestral": TIMESTRAL_ID,
}

PATCH = 32


def load_model(
    name: str,
    context: int,
    batch: int = 16,
    device: str = "cpu",
    normalize_inputs: bool = False,
):
    """Load one of the supported forecasters."""
    if name == "timesfm":
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            TIMESFM_ID, torch_compile=False
        )
        model.compile(
            timesfm.ForecastConfig(
                max_context=context,
                max_horizon=128,
                per_core_batch_size=batch,
                force_flip_invariance=False,
                infer_is_positive=False,
                normalize_inputs=normalize_inputs,
            )
        )
        return model
    if name == "bolt":
        from chronos import ChronosBoltPipeline

        pipe = ChronosBoltPipeline.from_pretrained(
            BOLT_ID, device_map=device, dtype=torch.float32
        )
        pipe.model.eval()
        return pipe
    if name == "timestral":
        from timestral import TimestralForecaster

        return TimestralForecaster.from_pretrained(TIMESTRAL_ID, device=device)
    raise ValueError(f"unknown model: {name}")


def forecast(
    name: str,
    model,
    x: np.ndarray,
    batch: int = 16,
    horizon: int = 32,
) -> np.ndarray:
    """Median forecast of ``horizon`` steps for every row of ``x``."""
    if name == "timesfm":
        out = []
        for i in range(0, len(x), batch):
            pred, _ = model.forecast(horizon, list(x[i : i + batch]))
            out.append(np.asarray(pred)[:, :horizon])
        return np.concatenate(out, axis=0)

    if name == "bolt":
        out = []
        for i in range(0, len(x), batch):
            chunk = torch.from_numpy(x[i : i + batch])
            quantiles, _ = model.predict_quantiles(
                chunk,
                prediction_length=horizon,
                quantile_levels=[0.5],
            )
            out.append(quantiles[..., 0].detach().cpu().numpy()[:, :horizon])
        return np.concatenate(out, axis=0)

    if name == "timestral":
        out = []
        for i in range(0, len(x), batch):
            result = model.forecast(x[i : i + batch], prediction_length=horizon)
            median = result.median
            if median.ndim == 3:
                median = median[:, 0, :]
            out.append(median.detach().cpu().numpy()[:, :horizon])
        return np.concatenate(out, axis=0)

    raise ValueError(f"unknown model: {name}")


def capture_timesfm(
    model,
    x: np.ndarray,
    horizon: int = 32,
    batch: int = 16,
    revin: bool = True,
    all_tokens: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return tokenizer and last-block states for each context.

    Parameters
    ----------
    model : TimesFM
        Compiled TimesFM 2.5 model.
    x : numpy.ndarray
        Contexts of shape ``(n, context)``; context must be a multiple of 32.
    horizon : int, optional
        Decode horizon; only the prefill state is used.
    batch : int, optional
        Forward batch size.
    revin : bool, optional
        If true, run the deployed ``decode`` path with per-patch revin; otherwise
        run a direct forward pass on raw patches.
    all_tokens : bool, optional
        If true, return every token instead of only the last token.

    Returns
    -------
    p0, p20 : numpy.ndarray
        States of shape ``(n, hidden)``, or ``(n, token, hidden)`` when
        ``all_tokens=True``.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] % PATCH:
        raise ValueError("x must be (n, context) with context divisible by 32")
    mm = model.model
    p0, p20 = [], []

    def tokenizer_hook(_module, _inputs, output):
        selected = output if all_tokens else output[:, -1]
        p0.append(selected.detach().cpu().numpy().astype(np.float64))

    def block_hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        selected = hidden if all_tokens else hidden[:, -1]
        p20.append(selected.detach().cpu().numpy().astype(np.float64))

    handles = [
        mm.tokenizer.register_forward_hook(tokenizer_hook),
        mm.stacked_xf[-1].register_forward_hook(block_hook),
    ]
    try:
        with torch.inference_mode():
            for i in range(0, len(x), batch):
                chunk = torch.from_numpy(x[i : i + batch])
                if revin:
                    masks = torch.zeros_like(chunk, dtype=torch.bool)
                    mm.decode(horizon, chunk, masks)
                else:
                    patches = chunk.reshape(len(chunk), -1, PATCH)
                    mm(patches, torch.zeros_like(patches))
    finally:
        for handle in handles:
            handle.remove()
    return np.concatenate(p0), np.concatenate(p20)
