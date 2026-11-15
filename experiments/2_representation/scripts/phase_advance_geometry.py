"""Compare p0/p20 rings across phase advances at b4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, geometry  # noqa: E402
from gap.plotting import TEXT_WIDTH, apply_style, save_figure  # noqa: E402

BAND = 4.0
DELTAS = np.arange(5) * np.pi / 4
PHASES = data.phase_grid(data.N_PHASE)
LAYERS = (0, 5, 10, 15, 20)
CONTEXT = 512
HORIZON = 32
BATCH = 32


def build(condition: str) -> tuple[np.ndarray, np.ndarray]:
    offset = 16 if condition == "target" else 15
    contexts = []
    for delta in DELTAS:
        initial = np.mod(PHASES - offset * delta, 2 * np.pi)
        x, _, _, _ = data.phase_advance_contexts(
            [BAND], [delta], initial, context=CONTEXT, horizon=HORIZON
        )
        contexts.append(x)
    return np.concatenate(contexts), np.tile(PHASES, len(DELTAS))


def metrics(
    states: np.ndarray, phases: np.ndarray, condition: str, layer: int
) -> list[dict]:
    records = []
    natural = geometry.harmonic_geometry(states[: len(PHASES)], phases[: len(PHASES)])
    for index, delta in enumerate(DELTAS):
        start = index * len(PHASES)
        block = states[start : start + len(PHASES)]
        result = geometry.harmonic_geometry(block, phases[: len(PHASES)])
        mean_angle, max_angle = geometry.plane_angles(natural["plane"], result["plane"])
        records.append(
            {
                "condition": condition,
                "layer": layer,
                "delta": float(delta),
                "harmonic_r2": result["harmonic_r2"],
                "radius": result["radius"],
                "plane_angle_mean": mean_angle,
                "plane_angle_max": max_angle,
                "center_shift": float(
                    np.linalg.norm(result["center"] - natural["center"])
                ),
            }
        )
    return records


def plot(states: dict[str, dict[int, np.ndarray]], figure: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.8), constrained_layout=True)
    for row, layer in enumerate((0, 20)):
        for column, condition in enumerate(("target", "last")):
            ax = axes[row, column]
            hidden = states[condition][layer]
            plane = geometry.pca_plane(hidden, 2)
            projected = (hidden - hidden.mean(axis=0)) @ plane.T
            color = np.repeat(DELTAS / np.pi, len(PHASES))
            ax.scatter(projected[:, 0], projected[:, 1], c=color, cmap="viridis", s=12)
            for phase in range(len(PHASES)):
                ax.plot(
                    projected[phase :: len(PHASES), 0],
                    projected[phase :: len(PHASES), 1],
                    color="0.65",
                    lw=0.5,
                    zorder=0,
                )
            ax.scatter(
                projected[: len(PHASES), 0],
                projected[: len(PHASES), 1],
                facecolors="none",
                edgecolors="black",
                s=24,
                linewidths=0.7,
                zorder=3,
            )
            label = (
                "fixed target phase" if condition == "target" else "fixed last phase"
            )
            ax.set_title(f"{'p0' if layer == 0 else 'p20'} · {label}", loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal", adjustable="datalim")
    image = axes[0, 0].collections[0]
    fig.colorbar(
        image,
        ax=axes,
        orientation="horizontal",
        fraction=0.025,
        pad=0.03,
        label=r"$\Delta/\pi$",
    )
    save_figure(fig, figure)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE.parent / "outputs/phase_advance_geometry.json",
    )
    parser.add_argument(
        "--figure", type=Path, default=HERE.parent / "figs/phase_advance_geometry.png"
    )
    args = parser.parse_args(argv)

    model = backends.load_model("timesfm", CONTEXT, BATCH)
    records = []
    states = {}
    for condition in ("target", "last"):
        x, phases = build(condition)
        captured = backends.capture_timesfm_layers(
            model, x, layers=LAYERS, horizon=HORIZON, batch=BATCH
        )
        states[condition] = captured
        for layer in LAYERS:
            records.extend(metrics(captured[layer], phases, condition, layer))
    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "band": BAND,
            "deltas": DELTAS.tolist(),
            "n_phase": len(PHASES),
            "layers": list(LAYERS),
            "conditions": ["fixed target phase", "fixed last phase"],
            "context": CONTEXT,
            "horizon": HORIZON,
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    plot(states, args.figure)
    print(f"wrote {args.output}")
    print(f"wrote {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
