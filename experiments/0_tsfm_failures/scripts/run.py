r"""Pure-tone failure census on pretrained forecasters.

Probes each model with 16 phases per integer/off-grid band and scores the median
forecast with the project's ``r`` / ``khat`` / ``delta_k``
metrics. Writes ``outputs/census.json`` and ``outputs/census.npz``.

Run from the experiment directory:
``../../.venv/bin/python scripts/run.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from models import MODEL_IDS, forecast, load_model  # noqa: E402

from gap import probe  # noqa: E402

DEFAULT_BANDS = "1,2,3,4,4.5,5,5.3,6,6.5,7,8,9,10,10.3,11,12,13,14,15"
DEFAULT_MODELS = "timesfm,bolt,timestral"


def parse_bands(text: str) -> list[float]:
    """Parse ``"1-15"`` or ``"1,3,5.3"`` into a sorted list of bands."""
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    bands = [float(x) for x in text.split(",")]
    return [int(b) if b.is_integer() else b for b in bands]


def make_probe(
    bands: list[float], n_phase: int, ctx: int, horizon: int
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Build the phase-resolved context/truth grid."""
    phases = 2 * np.pi * np.arange(n_phase) / n_phase
    u = np.arange(ctx + horizon)
    X, Y, keys = [], [], []
    for b in bands:
        full = np.sqrt(2.0) * np.cos(2 * np.pi * b * u[None, :] / 32 + phases[:, None])
        X.append(full[:, :ctx])
        Y.append(full[:, ctx:])
        keys.extend((b, float(phi)) for phi in phases)
    return (
        np.concatenate(X).astype(np.float32),
        np.concatenate(Y).astype(np.float32),
        keys,
    )


def score_cells(
    pred: np.ndarray, truth: np.ndarray, keys: list[tuple[float, float]]
) -> list[dict]:
    """Per-(band, phase) retention and complex amplitude ratio."""
    cells = []
    for (b, phi), p, y in zip(keys, pred, truth, strict=True):
        ratio = probe.khat(p, y, b)
        cells.append(
            {
                "b": b,
                "phi": phi,
                "r": probe.retention(p, y, b),
                "khat_real": ratio.real,
                "khat_imag": ratio.imag,
                "dk": probe.delta_k(p, y, b),
            }
        )
    return cells


def summarize(cells: list[dict]) -> dict:
    """Aggregate cells by band."""
    bands = sorted({c["b"] for c in cells})
    out = {}
    for b in bands:
        rows = [c for c in cells if c["b"] == b]
        r = np.array([c["r"] for c in rows])
        kh = np.array([complex(c["khat_real"], c["khat_imag"]) for c in rows])
        dk = np.array([c["dk"] for c in rows])
        out[str(b)] = {
            "r_mean": float(r.mean()),
            "r_sd": float(r.std()),
            "khat_real_mean": float(kh.real.mean()),
            "khat_imag_mean": float(kh.imag.mean()),
            "khat_abs_mean": float(np.abs(kh).mean()),
            "dk_mean": float(dk.mean()),
            "dk_sd": float(dk.std()),
        }
    return out


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--bands", default=DEFAULT_BANDS)
    ap.add_argument("--n-phase", type=int, default=16)
    ap.add_argument("--ctx-timesfm", type=int, default=512)
    ap.add_argument("--ctx-bolt", type=int, default=512)
    ap.add_argument("--ctx-timestral", type=int, default=8192)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output-dir", type=Path, default=HERE.parent / "outputs")
    args = ap.parse_args(argv)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    bands = parse_bands(args.bands)
    contexts = {
        "timesfm": args.ctx_timesfm,
        "bolt": args.ctx_bolt,
        "timestral": args.ctx_timestral,
    }
    print(f"probe: {len(bands)} bands x {args.n_phase} phases")
    print(f"device: {device}; contexts: {contexts}")

    out = {
        "design": {
            "bands": bands,
            "n_phase": args.n_phase,
            "contexts": contexts,
            "horizon": args.horizon,
            "amplitude": math.sqrt(2.0),
            "band_convention": "b cycles per 32 samples",
            "metric": "r = |z(pred)|^2 / |z(truth)|^2; khat = z(pred)/z(truth)",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "packages": {
                name: package_version(name)
                for name in ("timesfm", "chronos-forecasting", "timestral")
            },
        },
        "models": {},
    }

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        ctx = contexts[name]
        X, Y, keys = make_probe(bands, args.n_phase, ctx, args.horizon)
        print(f"\n== {name} (ctx {ctx}, {len(X)} rows) ==")
        t0 = time.time()
        model = load_model(name, ctx, args.batch, device)
        pred = forecast(name, model, X, args.batch, args.horizon)
        elapsed = time.time() - t0
        cells = score_cells(pred, Y, keys)
        summary = summarize(cells)
        out["models"][name] = {
            "id": MODEL_IDS[name],
            "context": ctx,
            "cells": cells,
            "bands": summary,
            "elapsed_s": elapsed,
        }
        arrays[f"{name}_pred"] = pred
        arrays["truth"] = Y
        print(
            f"  {elapsed:.1f}s; "
            + " ".join(f"b{b}:{summary[str(b)]['r_mean']:.3f}" for b in bands)
        )

    path = out_dir / "census.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(out_dir / "census.npz", **arrays)
    print(f"\nwrote {path}")
    print(f"wrote {out_dir / 'census.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
