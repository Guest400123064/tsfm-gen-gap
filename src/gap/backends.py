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


def forecast_with_state_delta(
    model,
    x: np.ndarray,
    delta: np.ndarray | None = None,
    horizon: int = 32,
) -> np.ndarray:
    """Median forecast after adding ``delta`` to the last block's last token.

    Parameters
    ----------
    model : TimesFM
        Compiled TimesFM 2.5 wrapper.
    x : numpy.ndarray
        Contexts of shape ``(n, context)``; context must be a multiple of 32.
    delta : numpy.ndarray, optional
        State perturbation of shape ``(n, hidden)`` applied to ``p20`` at the
        last token. ``None`` runs the unmodified deployed path.
    horizon : int, optional
        Number of forecast steps to return, taken from the native 128-step
        point output.

    Returns
    -------
    numpy.ndarray
        Median forecasts of shape ``(n, horizon)``.
    """
    mm = model.model
    chunk = torch.from_numpy(np.asarray(x, dtype=np.float32))
    masks = torch.zeros_like(chunk, dtype=torch.bool)
    handle = None
    if delta is not None:
        delta_t = torch.from_numpy(np.asarray(delta, dtype=np.float32))

        def hook(_module, _inputs, output):
            hidden, cache = output
            hidden = hidden.clone()
            hidden[:, -1] += delta_t
            return hidden, cache

        handle = mm.stacked_xf[-1].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            point, _, _ = mm.decode(int(mm.o), chunk, masks)
    finally:
        if handle is not None:
            handle.remove()
    prediction = point[:, -1, :, mm.aridx].detach().cpu().numpy()
    return prediction[:, :horizon]


def capture_timesfm_layers(
    model,
    x: np.ndarray,
    layers: tuple[int, ...] = (0, 20),
    horizon: int = 32,
    batch: int = 16,
    revin: bool = True,
    full_layers: tuple[int, ...] = (),
) -> dict[int, np.ndarray]:
    """Return last-token states at selected TimesFM layers for each context.

    Layer ``p0`` is the tokenizer output; ``pN`` for ``N >= 1`` is the output
    of the 1-indexed block ``N`` (``p5 = stacked_xf[4]``).

    Parameters
    ----------
    model : TimesFM
        Compiled TimesFM 2.5 model.
    x : numpy.ndarray
        Contexts of shape ``(n, context)``; context must be a multiple of 32.
    layers : tuple of int, optional
        Layers to capture. ``0`` is the tokenizer and ``1..n_blocks`` are the
        stacked transformer blocks.
    horizon : int, optional
        Decode horizon; only the prefill state is used.
    batch : int, optional
        Forward batch size.
    revin : bool, optional
        If true, run the deployed ``decode`` path with per-patch revin; otherwise
        run a direct forward pass on raw patches.
    full_layers : tuple of int, optional
        Layers in ``layers`` to return with every token. Other layers return
        only the last token to bound memory.

    Returns
    -------
    dict
        States keyed by layer, of shape ``(n, hidden)``, or ``(n, token, hidden)``
        for layers in ``full_layers``.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] % PATCH:
        raise ValueError("x must be (n, context) with context divisible by 32")
    mm = model.model
    if revin and horizon > getattr(mm, "o", horizon):
        raise ValueError(
            "layer capture uses one prefill; horizon must not exceed output patch"
        )
    n_blocks = len(mm.stacked_xf)
    layers = tuple(dict.fromkeys(layers))
    if not layers:
        raise ValueError("layers must not be empty")
    if any(not isinstance(p, int) or not 0 <= p <= n_blocks for p in layers):
        raise ValueError(f"layers must be integers in [0, {n_blocks}]")
    full_layer_set = set(full_layers)
    if not full_layer_set <= set(layers):
        raise ValueError("full_layers must be a subset of layers")

    captured = {p: [] for p in layers}

    def hook(layer):
        def record(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if layer not in full_layer_set:
                hidden = hidden[:, -1]
            captured[layer].append(hidden.detach().cpu().numpy().astype(np.float64))

        return record

    modules = ({0: mm.tokenizer} if 0 in layers else {}) | {
        p: mm.stacked_xf[p - 1] for p in layers if p
    }
    handles = [module.register_forward_hook(hook(p)) for p, module in modules.items()]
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
    return {p: np.concatenate(parts) for p, parts in captured.items()}


def capture_timesfm(
    model,
    x: np.ndarray,
    horizon: int = 32,
    batch: int = 16,
    revin: bool = True,
    all_tokens: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return tokenizer and last-block last-token states for each context.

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
    layers = (0, len(model.model.stacked_xf))
    states = capture_timesfm_layers(
        model,
        x,
        layers,
        horizon=horizon,
        batch=batch,
        revin=revin,
        full_layers=layers if all_tokens else (),
    )
    return states[0], states[layers[-1]]
