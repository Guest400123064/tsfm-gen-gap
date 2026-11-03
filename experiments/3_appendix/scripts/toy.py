"""Raw-waveform SimTFM with a controlled patch-window knob."""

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

from gap import geometry  # noqa: E402
from gap.model import SimTFM  # noqa: E402
from gap.probe import delta_k, retention  # noqa: E402

K = 32
CONTEXT = 16
TRAIN_BANDS = [4, 8]
TEST_BANDS = [4, 5, 6, 7, 8]
STEPS = 2000
BATCH = 64
HIDDEN = 64


def window(alpha: float) -> np.ndarray:
    """Blend a rectangular and a Hann window."""
    tau = np.arange(K)
    hann = 0.5 * (1 - np.cos(2 * math.pi * tau / (K - 1)))
    return (1 - alpha) + alpha * hann


def make_batch(
    batch: int, bands: list[int], alpha: float, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch of pure tones and their next patches."""
    band = rng.choice(bands, size=batch)
    phase = rng.uniform(0, 2 * math.pi, batch)
    t = np.arange((CONTEXT + 1) * K)
    signal = math.sqrt(2) * np.cos(
        2 * math.pi * band[:, None] * t[None, :] / K + phase[:, None]
    )
    patches = signal.reshape(batch, CONTEXT + 1, K)
    inputs = patches[:, :CONTEXT] * window(alpha)[None, None, :]
    return (
        torch.from_numpy(inputs.reshape(batch, -1)).float(),
        torch.from_numpy(patches[:, 1:]).float(),
    )


def train(alpha: float, seed: int) -> tuple[SimTFM, list[float]]:
    """Train SimTFM on the sparse diet."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SimTFM(
        hidden_size=HIDDEN,
        num_attn_heads=4,
        num_layers=2,
        patch_size=K,
        context_size=CONTEXT * K,
        use_glu=True,
        head_type="silu",
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for step in range(STEPS):
        x, y = make_batch(BATCH, TRAIN_BANDS, alpha, rng)
        prediction, _, _ = model(x)
        loss = torch.mean((prediction - y) ** 2)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 500 == 0:
            print(f"  alpha={alpha} step={step + 1} loss={losses[-1]:.4f}")
    return model, losses


def evaluate(model: SimTFM, alpha: float) -> dict:
    """Held-out band retention and last-layer ring geometry."""
    phases = 2 * math.pi * np.arange(32) / 32
    metrics = {}
    model.eval()
    for band in TEST_BANDS:
        t = np.arange((CONTEXT + 1) * K)
        signal = math.sqrt(2) * np.cos(
            2 * math.pi * band * t[None, :] / K + phases[:, None]
        )
        patches = signal.reshape(len(phases), CONTEXT + 1, K)
        inputs = patches[:, :CONTEXT] * window(alpha)[None, None, :]
        with torch.no_grad():
            prediction, hidden, _ = model(
                torch.from_numpy(inputs.reshape(len(phases), -1)).float()
            )
        pred_patch = prediction[:, -1].numpy()
        true_patch = patches[:, CONTEXT]
        hidden_last = hidden[:, -1].numpy()
        ring = geometry.harmonic_geometry(hidden_last, phases)
        metrics[str(band)] = {
            "r": float(
                np.median(
                    [
                        retention(pred_patch[i], true_patch[i], band)
                        for i in range(len(phases))
                    ]
                )
            ),
            "dk": float(
                np.median(
                    [
                        delta_k(pred_patch[i], true_patch[i], band)
                        for i in range(len(phases))
                    ]
                )
            ),
            "ring_r2": ring["harmonic_r2"],
        }
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--alphas", default="0.0,0.5,1.0", help="comma-separated window blends"
    )
    parser.add_argument("--output", type=Path, default=HERE.parent / "outputs/toy.json")
    args = parser.parse_args(argv)

    output = {
        "design": {
            "train_bands": TRAIN_BANDS,
            "test_bands": TEST_BANDS,
            "steps": STEPS,
            "hidden": HIDDEN,
            "model": "SimTFM, nonlinear GLU encoder + SiLU residual head",
            "window": "blend rectangular to Hann",
        },
        "runs": {},
    }
    for alpha in [float(item) for item in args.alphas.split(",")]:
        print(f"alpha={alpha}")
        start = time.time()
        model, losses = train(alpha, args.seed)
        metrics = evaluate(model, alpha)
        output["runs"][f"{alpha:g}"] = {
            "alpha": alpha,
            "final_loss": losses[-1],
            "elapsed_s": time.time() - start,
            "metrics": metrics,
        }
        print(json.dumps(metrics, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
