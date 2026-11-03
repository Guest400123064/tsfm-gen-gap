"""DFT-input toy with a controlled cross-bin coupling knob."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import geometry  # noqa: E402
from gap.probe import delta_k, retention  # noqa: E402

K = 32
CONTEXT = 16
BANDS = [4, 5, 6, 7, 8]
ALPHAS = [0.0, 0.1, 0.2, 0.3]
STEPS = 1200
BATCH = 64
HIDDEN = 32


def mixing(alpha: float) -> np.ndarray:
    """Neighbor coupling on the real DFT bins."""
    neighbor = 0.5 * (np.eye(K // 2 + 1, k=1) + np.eye(K // 2 + 1, k=-1))
    return (1 - alpha) * np.eye(K // 2 + 1) + alpha * neighbor


def make_batch(
    batch: int, bands: list[int], alpha: float, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample DFT features and the next patch's spectrum."""
    band = rng.choice(bands, size=batch)
    phase = rng.uniform(0, 2 * math.pi, batch)
    t = np.arange((CONTEXT + 1) * K)
    signal = math.sqrt(2) * np.cos(
        2 * math.pi * band[:, None] * t[None, :] / K + phase[:, None]
    )
    patches = signal.reshape(batch, CONTEXT + 1, K)
    spectra = np.fft.rfft(patches, axis=-1, norm="ortho")
    mixed = spectra @ mixing(alpha).T
    context = mixed[:, :CONTEXT]
    target = spectra[:, CONTEXT]
    features = np.concatenate([context.real, context.imag], axis=-1)
    labels = np.concatenate([target.real, target.imag], axis=-1)
    return (
        torch.from_numpy(features).float(),
        torch.from_numpy(labels).float(),
    )


class DFTTransformer(nn.Module):
    """Small transformer over mixed DFT features."""

    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(2 * (K // 2 + 1), HIDDEN)
        self.position = nn.Parameter(torch.randn(1, CONTEXT, HIDDEN) * 0.02)
        layer = nn.TransformerEncoderLayer(
            HIDDEN,
            4,
            dim_feedforward=2 * HIDDEN,
            batch_first=True,
            dropout=0.0,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.output = nn.Linear(HIDDEN, 2 * (K // 2 + 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(self.input(x) + self.position)
        return hidden[:, -1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.encode(x))


def train(alpha: float, seed: int) -> tuple[DFTTransformer, list[float]]:
    """Train the DFT transport toy."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DFTTransformer()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for step in range(STEPS):
        x, y = make_batch(BATCH, BANDS, alpha, rng)
        prediction = model(x)
        loss = torch.mean((prediction - y) ** 2)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(float(loss))
        if (step + 1) % 300 == 0:
            print(f"  alpha={alpha} step={step + 1} loss={losses[-1]:.4f}")
    return model, losses


def evaluate(model: DFTTransformer, alpha: float) -> dict:
    """Retention and ring geometry on held-out phases."""
    phases = 2 * math.pi * np.arange(32) / 32
    metrics = {}
    model.eval()
    for band in BANDS:
        t = np.arange((CONTEXT + 1) * K)
        signal = math.sqrt(2) * np.cos(
            2 * math.pi * band * t[None, :] / K + phases[:, None]
        )
        patches = signal.reshape(len(phases), CONTEXT + 1, K)
        spectra = np.fft.rfft(patches, axis=-1, norm="ortho")
        mixed = spectra @ mixing(alpha).T
        features = np.concatenate(
            [mixed[:, :CONTEXT].real, mixed[:, :CONTEXT].imag], axis=-1
        )
        with torch.no_grad():
            prediction = model(torch.from_numpy(features).float()).numpy()
            hidden = model.encode(torch.from_numpy(features).float()).numpy()
        pred_spec = prediction[:, : K // 2 + 1] + 1j * prediction[:, K // 2 + 1 :]
        true_spec = spectra[:, CONTEXT]
        pred_wave = np.fft.irfft(pred_spec, n=K, axis=1, norm="ortho")
        true_wave = np.fft.irfft(true_spec, n=K, axis=1, norm="ortho")
        metrics[str(band)] = {
            "r": float(
                np.median(
                    [
                        retention(pred_wave[i], true_wave[i], band)
                        for i in range(len(phases))
                    ]
                )
            ),
            "dk": float(
                np.median(
                    [
                        delta_k(pred_wave[i], true_wave[i], band)
                        for i in range(len(phases))
                    ]
                )
            ),
            "ring_r2": geometry.harmonic_geometry(hidden, phases)["harmonic_r2"],
        }
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=HERE.parent / "outputs/dft.json")
    args = parser.parse_args(argv)

    output = {"design": {"bands": BANDS, "alphas": ALPHAS, "steps": STEPS}, "runs": {}}
    for alpha in ALPHAS:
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
