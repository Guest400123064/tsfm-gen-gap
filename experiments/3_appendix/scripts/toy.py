"""Sparse-support SimTFM toy with broad phase advances."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import data, geometry, probe  # noqa: E402
from gap.model import SimTFM  # noqa: E402

K = data.DEFAULT_PERIOD
N_PATCH = 16
CONTEXT = N_PATCH * K
HORIZON = K
TRAIN_BANDS = [4, 8]
NATURAL_BANDS = [*range(1, 16), 5.3, 10.3]
CONTROLLED_BANDS = [4, 5, 5.3, 7, 8, 10.3]
DELTAS = np.arange(20) * np.pi / 10
N_PHASE = 16
PHASES = data.phase_grid(N_PHASE)
STEPS = 2000
BATCH = 64
HIDDEN = 64
SEEDS = "0,1,2"
SHUFFLE_SEED = 0
SQRT2 = math.sqrt(2.0)


def _advance_sequences(
    band: np.ndarray, phase: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build rotated-patch contexts and the next patch for paired parameters."""
    u = np.arange(K)
    j = np.arange(N_PATCH)
    x = SQRT2 * np.cos(
        2 * math.pi * band[:, None, None] * u[None, None, :] / K
        + phase[:, None, None]
        + j[None, :, None] * delta[:, None, None]
    )
    y = SQRT2 * np.cos(
        2 * math.pi * band[:, None] * u[None, :] / K
        + phase[:, None]
        + N_PATCH * delta[:, None]
    )
    return x.reshape(len(band), CONTEXT), y


def make_batch(
    batch: int, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample sparse-band contexts with a broad per-patch phase advance."""
    band = rng.choice(TRAIN_BANDS, size=batch)
    phase = rng.uniform(0, 2 * math.pi, batch)
    delta = rng.uniform(0, 2 * math.pi, batch)
    x, y = _advance_sequences(band, phase, delta)
    return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def train(seed: int, steps: int, batch: int) -> tuple[SimTFM, list[float]]:
    """Train SimTFM to continue a rotated pure tone."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SimTFM(
        hidden_size=HIDDEN,
        num_attn_heads=4,
        num_layers=2,
        patch_size=K,
        context_size=CONTEXT,
        use_glu=True,
        head_type="silu",
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for step in range(steps):
        x, y = make_batch(batch, rng)
        prediction, _, _ = model(x)
        loss = torch.mean((prediction[:, -1] - y) ** 2)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
        if (step + 1) % max(1, steps // 4) == 0 or step + 1 == steps:
            print(f"  seed={seed} step={step + 1} loss={losses[-1]:.4f}", flush=True)
    return model, losses


def _forward(model: SimTFM, x: np.ndarray, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Last-patch predictions and hidden states, evaluated in batches."""
    model.eval()
    predictions, hidden = [], []
    with torch.no_grad():
        for start in range(0, len(x), batch):
            pred, state, _ = model(torch.from_numpy(x[start : start + batch]))
            predictions.append(pred[:, -1].numpy())
            hidden.append(state[:, -1].numpy())
    return np.concatenate(predictions), np.concatenate(hidden)


def _decode(
    states: np.ndarray, target: np.ndarray, folds: np.ndarray
) -> dict[str, float]:
    """Linear target-phasor decode with mean and shuffled-target controls."""
    rng = np.random.default_rng(SHUFFLE_SEED)
    shuffled = target[rng.permutation(len(target))]
    return {
        "linear_r2": probe.cv_probe(states, target, folds)["r2"],
        "mean_r2": probe.cv_probe(states, target, folds, kind="mean")["r2"],
        "shuffle_r2": probe.cv_probe(states, shuffled, folds)["r2"],
    }


def _phasor(rows: np.ndarray, band: float) -> np.ndarray:
    coefficients = np.asarray([probe.project(row, band) for row in rows])
    return np.column_stack([coefficients.real, coefficients.imag])


def evaluate_natural(model: SimTFM, batch: int) -> dict:
    """Held-out-phase natural continuation and target decoding."""
    x, y, keys, _ = data.pure_tone_contexts(
        NATURAL_BANDS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    prediction, hidden = _forward(model, x, batch)
    bands = np.asarray([key[0] for key in keys])
    folds = np.tile(np.arange(N_PHASE), len(NATURAL_BANDS))
    records = {}
    for band in NATURAL_BANDS:
        mask = bands == band
        predicted = prediction[mask]
        truth = y[mask]
        retention = [
            probe.retention(predicted[i], truth[i], band) for i in range(len(truth))
        ]
        phasor_error = [
            probe.delta_k(predicted[i], truth[i], band) for i in range(len(truth))
        ]
        records[f"{band:g}"] = {
            "r": float(np.median(retention)),
            "dk": float(np.median(phasor_error)),
            "ring_r2": float(
                geometry.harmonic_geometry(hidden[mask], PHASES)["harmonic_r2"]
            ),
            "target": _decode(hidden[mask], _phasor(truth, band), folds[mask]),
        }
    return records


def evaluate_controlled(model: SimTFM, batch: int) -> dict:
    """Advance grid at training and held-out bands."""
    x, y, keys, _ = data.phase_advance_contexts(
        CONTROLLED_BANDS, DELTAS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    prediction, hidden = _forward(model, x, batch)
    bands = np.asarray([key[0] for key in keys])
    advances = np.asarray([key[1] for key in keys])
    records = {}
    for band in CONTROLLED_BANDS:
        band_mask = bands == band
        truth = y[band_mask]
        cells = {}
        for delta in DELTAS:
            mask = band_mask & (advances == delta)
            retention = [
                probe.retention(prediction[i], y[i], band) for i in np.flatnonzero(mask)
            ]
            phasor_error = [
                probe.delta_k(prediction[i], y[i], band) for i in np.flatnonzero(mask)
            ]
            cells[f"{delta:.4f}"] = {
                "delta": float(delta),
                "r": float(np.median(retention)),
                "dk": float(np.median(phasor_error)),
                "ring_r2": float(
                    geometry.harmonic_geometry(hidden[mask], PHASES)["harmonic_r2"]
                ),
            }
        band_folds = np.searchsorted(DELTAS, advances[band_mask])
        records[f"{band:g}"] = {
            "deltas": cells,
            "target": _decode(hidden[band_mask], _phasor(truth, band), band_folds),
        }
    return records


def check_semantics() -> None:
    """Fail fast if the controlled stimuli or training batches lose their meaning."""
    if not set(TRAIN_BANDS) <= set(CONTROLLED_BANDS):
        raise AssertionError("training bands must appear in the controlled grid")
    for band in CONTROLLED_BANDS:
        if np.min(np.abs(DELTAS - data.natural_delta(band))) > 1e-9:
            raise AssertionError(f"natural advance of b{band} is not on the grid")

    phases = np.array([0.0, 0.7])
    for band in TRAIN_BANDS:
        x, y, _, _ = data.phase_advance_contexts(
            [band], [0.0], phases, context=2 * K, horizon=HORIZON
        )
        last = x.reshape(len(phases), 2, K)[:, -1]
        if not np.allclose(y, np.tile(last, (1, 1)), atol=1e-5):
            raise AssertionError("zero advance must copy the last patch")
        delta = 0.9
        x, y, _, _ = data.phase_advance_contexts(
            [band], [delta], phases, context=2 * K, horizon=HORIZON
        )
        last = x.reshape(len(phases), 2, K)[:, -1]
        if abs(probe.khat(y[0], last[0], band) - np.exp(1j * delta)) > 1e-5:
            raise AssertionError("target must advance by the sampled phase delta")

    x, y = make_batch(8, np.random.default_rng(0))
    if x.shape != (8, CONTEXT) or y.shape != (8, K):
        raise AssertionError("unexpected training-batch shape")
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise AssertionError("training batch contains non-finite values")

    band = np.array([4.0])
    phase = np.array([0.7])
    delta = np.array([0.9])
    train_x, train_y = _advance_sequences(band, phase, delta)
    ref_x, ref_y, _, _ = data.phase_advance_contexts(
        [4.0], [0.9], phase, context=CONTEXT, horizon=HORIZON
    )
    if not (np.allclose(train_x, ref_x) and np.allclose(train_y, ref_y)):
        raise AssertionError("training batch disagrees with the shared generator")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default=SEEDS, help="comma-separated seeds")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--output", type=Path, default=HERE.parent / "outputs/toy.json")
    args = parser.parse_args(argv)

    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    if args.steps <= 0 or args.batch <= 0:
        raise ValueError("steps and batch must be positive")
    check_semantics()

    output = {
        "design": {
            "model": "SimTFM: GLU patch encoder + SiLU residual head",
            "train_bands": TRAIN_BANDS,
            "natural_bands": NATURAL_BANDS,
            "controlled_bands": CONTROLLED_BANDS,
            "deltas": DELTAS.tolist(),
            "n_phase": N_PHASE,
            "patch": K,
            "context": CONTEXT,
            "horizon": HORIZON,
            "steps": args.steps,
            "batch": args.batch,
            "seeds": seeds,
            "hidden": HIDDEN,
            "layers": 2,
            "heads": 4,
            "training": (
                "phase uniform on [0, 2*pi); per-sequence per-patch advance "
                "uniform on [0, 2*pi); no window sweep"
            ),
            "natural_split": "leave-one-phase-out within band",
            "controlled_split": "leave-one-advance-out within band",
            "controls": "training-fold mean and one fixed-seed target shuffle",
        },
        "runs": {},
    }
    for seed in seeds:
        print(f"seed={seed}", flush=True)
        start = time.time()
        model, losses = train(seed, args.steps, args.batch)
        natural = evaluate_natural(model, args.batch)
        controlled = evaluate_controlled(model, args.batch)
        output["runs"][str(seed)] = {
            "seed": seed,
            "final_loss": losses[-1],
            "elapsed_s": time.time() - start,
            "natural": natural,
            "controlled": controlled,
        }
        print(json.dumps(natural, indent=2), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
