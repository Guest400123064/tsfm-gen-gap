"""Adapters for the pretrained models in experiment 0."""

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


def load_model(name: str, ctx: int, batch: int, device: str):
    """Load one of the supported forecasters."""
    if name == "timesfm":
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            TIMESFM_ID, torch_compile=False
        )
        model.compile(
            timesfm.ForecastConfig(
                max_context=ctx,
                max_horizon=128,
                per_core_batch_size=batch,
                force_flip_invariance=False,
                infer_is_positive=False,
                normalize_inputs=False,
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


def forecast(name: str, model, X: np.ndarray, batch: int, horizon: int) -> np.ndarray:
    """Median forecast of ``horizon`` steps for every row of ``X``."""
    if name == "timesfm":
        out = []
        for i in range(0, len(X), batch):
            chunk = list(X[i : i + batch])
            pred, _ = model.forecast(horizon, chunk)
            out.append(np.asarray(pred)[:, :horizon])
        return np.concatenate(out, axis=0)

    if name == "bolt":
        out = []
        for i in range(0, len(X), batch):
            chunk = torch.from_numpy(X[i : i + batch])
            quantiles, _ = model.predict_quantiles(
                chunk,
                prediction_length=horizon,
                quantile_levels=[0.5],
            )
            out.append(quantiles[..., 0].detach().cpu().numpy()[:, :horizon])
        return np.concatenate(out, axis=0)

    if name == "timestral":
        out = []
        for i in range(0, len(X), batch):
            forecast = model.forecast(X[i : i + batch], prediction_length=horizon)
            med = forecast.median
            if med.ndim == 3:
                med = med[:, 0, :]
            out.append(med.detach().cpu().numpy()[:, :horizon])
        return np.concatenate(out, axis=0)

    raise ValueError(f"unknown model: {name}")
