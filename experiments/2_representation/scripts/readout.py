"""Within-band and pooled phasor readers scored as 32-step forecasts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import probe  # noqa: E402

HORIZON = 32
LAYER = "p20"
BLOCK = 10
READERS = ("ring", "pca2", "pca4")
TAU = np.arange(HORIZON)


def target_phasors(target: np.ndarray, bands: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            [probe.project(target[i, k], band) for k in range(target.shape[1])]
            for i, band in enumerate(bands)
        ]
    )


def ring_features(
    train: np.ndarray, test: np.ndarray, phases: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    even = np.arange(0, len(phases), 2)
    odd = np.arange(1, len(phases), 2)
    design = np.column_stack(
        [np.ones(len(even)), np.cos(phases[even]), np.sin(phases[even])]
    )
    center, a, b = np.linalg.lstsq(design, train[even], rcond=None)[0]
    coefficients = np.column_stack([a, b])
    plane = np.linalg.svd(coefficients, full_matrices=False)[0].T
    return (train[even] - center) @ plane.T, (test[odd] - center) @ plane.T


def pca_features(
    train: np.ndarray, test: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    even = np.arange(0, len(train), 2)
    odd = np.arange(1, len(test), 2)
    center = train[even].mean(axis=0)
    _, _, vt = np.linalg.svd(train[even] - center, full_matrices=False)
    components = vt[:k]
    return (train[even] - center) @ components.T, (test[odd] - center) @ components.T


def fit_phasor(
    features_train: np.ndarray,
    features_test: np.ndarray,
    z_train: np.ndarray,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    y = np.column_stack([z_train.real, z_train.imag])
    prediction = probe.ridge_fit_predict(
        features_train, y, features_test, groups=groups
    )
    return prediction[:, 0] + 1j * prediction[:, 1]


def waveform(z: np.ndarray, band: float) -> np.ndarray:
    return np.real(z[:, None] * np.exp(1j * 2 * np.pi * band * TAU[None, :] / HORIZON))


def nmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((prediction - target) ** 2) / np.mean(target**2))


def within_band(
    states: np.ndarray,
    target: np.ndarray,
    band: float,
    phases: np.ndarray,
    z_target: np.ndarray,
) -> dict:
    even = np.arange(0, len(phases), 2)
    odd = np.arange(1, len(phases), 2)
    result = {}
    for reader in READERS:
        if reader == "ring":
            features_train, features_test = ring_features(states, states, phases)
        else:
            features_train, features_test = pca_features(
                states, states, 2 if reader == "pca2" else 4
            )
        z_hat = fit_phasor(features_train, features_test, z_target[even])
        result[reader] = nmse(waveform(z_hat, band), target[odd])
        shuffled = np.random.default_rng(0).permutation(z_target[even])
        z_shuffle = fit_phasor(features_train, features_test, shuffled)
        result[f"{reader}_shuffle"] = nmse(waveform(z_shuffle, band), target[odd])
    mean_z = np.full(len(odd), z_target[even].mean())
    result["mean"] = nmse(waveform(mean_z, band), target[odd])
    return result


def pooled(
    states: np.ndarray,
    target: np.ndarray,
    bands: np.ndarray,
    phases: np.ndarray,
    z_target: np.ndarray,
) -> tuple[dict[float, float], dict[float, float]]:
    pooled_nmse = {}
    shuffle_nmse = {}
    n_band = len(bands)
    for start in range(0, n_band, BLOCK):
        stop = min(start + BLOCK, n_band)
        held = np.arange(start, stop)
        train = np.setdiff1d(np.arange(n_band), held)
        train_states = states[train].reshape(-1, states.shape[-1])
        test_states = states[held].reshape(-1, states.shape[-1])
        train_z = z_target[train].reshape(-1)
        train_groups = np.repeat(train, len(phases))
        z_hat = fit_phasor(train_states, test_states, train_z, train_groups).reshape(
            len(held), len(phases)
        )
        shuffled = np.random.default_rng(0).permutation(train_z)
        z_shuffle = fit_phasor(
            train_states, test_states, shuffled, train_groups
        ).reshape(len(held), len(phases))
        for offset, index in enumerate(held):
            band = float(bands[index])
            pooled_nmse[band] = nmse(waveform(z_hat[offset], band), target[index])
            shuffle_nmse[band] = nmse(waveform(z_shuffle[offset], band), target[index])
    return pooled_nmse, shuffle_nmse


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--states", type=Path, default=HERE.parent / "outputs/states.npz"
    )
    parser.add_argument(
        "--geometry", type=Path, default=HERE.parent / "outputs/geometry.json"
    )
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/readout.json"
    )
    args = parser.parse_args(argv)

    cache = np.load(args.states)
    bands = cache["bands"]
    phases = cache["phases"]
    target = cache["target"].reshape(len(bands), len(phases), HORIZON)
    states = cache[LAYER].reshape(len(bands), len(phases), -1)
    states_p0 = cache["p0"].reshape(len(bands), len(phases), -1)
    z_target = target_phasors(target, bands)
    geometry = json.loads(args.geometry.read_text())
    model = {float(record["b"]): record for record in geometry["bands"]}
    within = {
        float(band): within_band(
            states[index], target[index], float(band), phases, z_target[index]
        )
        for index, band in enumerate(bands)
    }
    within_p0 = {
        float(band): within_band(
            states_p0[index], target[index], float(band), phases, z_target[index]
        )
        for index, band in enumerate(bands)
    }
    pooled_nmse, shuffle_nmse = pooled(states, target, bands, phases, z_target)

    cells = []
    for band in bands:
        key = float(band)
        model_record = model[key]
        cell = {
            "b": key,
            "nmse_model": model_record["nmse"],
            "e_in_model": model_record["e_in"],
            "e_out_model": model_record["e_out"],
            "within": within[key],
            "pooled": pooled_nmse.get(key),
            "pooled_shuffle": shuffle_nmse.get(key),
        }
        cell["within_best"] = min(within[key][reader] for reader in READERS)
        cell["pooled_ratio_to_e_in"] = (
            pooled_nmse[key] / model_record["e_in"]
            if key in pooled_nmse and model_record["e_in"] > 0
            else None
        )
        cells.append(cell)
        print(
            f"b={band:g} model={cell['nmse_model']:.3f} "
            f"e_in={cell['e_in_model']:.3f} within={cell['within_best']:.3f} "
            f"pooled={cell['pooled']:.3f}"
        )

    def fraction(records: list[dict], key: str) -> float:
        return float(
            np.mean([record[key] < record["e_in_model"] for record in records])
        )

    within_best_fraction = fraction(cells, "within_best")
    within_ring_fraction = float(
        np.mean([cell["within"]["ring"] < cell["e_in_model"] for cell in cells])
    )
    within_pca2_fraction = float(
        np.mean([cell["within"]["pca2"] < cell["e_in_model"] for cell in cells])
    )
    within_pca4_fraction = float(
        np.mean([cell["within"]["pca4"] < cell["e_in_model"] for cell in cells])
    )
    pooled_fraction = fraction(cells, "pooled")
    failing = [cell for cell in cells if cell["nmse_model"] > 0.5]
    working = [cell for cell in cells if cell["nmse_model"] < 0.05]
    pooled_failing_fraction = fraction(failing, "pooled")
    pooled_failing_joint_fraction = float(
        np.mean(
            [
                cell["pooled"] < cell["e_in_model"]
                and cell["pooled"] < cell["pooled_shuffle"]
                for cell in failing
            ]
        )
    )
    pooled_working_fraction = fraction(working, "pooled")
    pooled_failing_median = float(np.median([cell["pooled"] for cell in failing]))
    model_failing_median = float(np.median([cell["e_in_model"] for cell in failing]))
    shuffle_failing_median = float(
        np.median([cell["pooled_shuffle"] for cell in failing])
    )
    p0_cells = [
        {
            "b": float(band),
            "e_in_model": model[float(band)]["e_in"],
            "within": within_p0[float(band)],
        }
        for band in bands
    ]
    for cell in p0_cells:
        cell["within_best"] = min(cell["within"][reader] for reader in READERS)
    p0_best_fraction = fraction(p0_cells, "within_best")
    p0_ring_fraction = float(
        np.mean([cell["within"]["ring"] < cell["e_in_model"] for cell in p0_cells])
    )
    p0_pca2_fraction = float(
        np.mean([cell["within"]["pca2"] < cell["e_in_model"] for cell in p0_cells])
    )
    p0_pca4_fraction = float(
        np.mean([cell["within"]["pca4"] < cell["e_in_model"] for cell in p0_cells])
    )
    branch = (
        "A"
        if pooled_failing_fraction > 0.5
        else "B"
        if within_best_fraction > 0.5
        else "C"
    )
    output = {
        "design": {
            "layer": LAYER,
            "bands": bands.tolist(),
            "n_phase": len(phases),
            "readers": list(READERS),
            "split": "even phases train / odd phases test within band",
            "pooled": (
                f"contiguous blocks of {BLOCK} bands; state->target phasor; "
                "synthesize with b"
            ),
            "metric": "NMSE; model comparison uses E_in because probe has zero E_out",
        },
        "summary": {
            "within_best_beats_e_in_fraction": within_best_fraction,
            "within_ring_beats_e_in_fraction": within_ring_fraction,
            "within_pca2_beats_e_in_fraction": within_pca2_fraction,
            "within_pca4_beats_e_in_fraction": within_pca4_fraction,
            "pooled_beats_e_in_fraction": pooled_fraction,
            "pooled_failing_beats_e_in_fraction": pooled_failing_fraction,
            "pooled_failing_beats_model_and_shuffle_fraction": (
                pooled_failing_joint_fraction
            ),
            "pooled_working_beats_e_in_fraction": pooled_working_fraction,
            "failing_n": len(failing),
            "working_n": len(working),
            "pooled_failing_median_nmse": pooled_failing_median,
            "model_failing_median_e_in": model_failing_median,
            "pooled_failing_shuffle_median": shuffle_failing_median,
            "p0_within_best_beats_e_in_fraction": p0_best_fraction,
            "p0_within_ring_beats_e_in_fraction": p0_ring_fraction,
            "p0_within_pca2_beats_e_in_fraction": p0_pca2_fraction,
            "p0_within_pca4_beats_e_in_fraction": p0_pca4_fraction,
            "branch": branch,
        },
        "p0_bands": p0_cells,
        "bands": cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["summary"], indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
