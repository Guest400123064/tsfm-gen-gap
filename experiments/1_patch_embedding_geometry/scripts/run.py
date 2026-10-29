"""Measure harmonic pure-tone geometry in TimesFM patch embeddings."""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "0_tsfm_failures" / "scripts"))

from models import load_model  # noqa: E402


def patches(b: float, phases: np.ndarray) -> np.ndarray:
    t = np.arange(32)
    x = np.sqrt(2.0) * np.cos(2 * np.pi * b * t[None, :] / 32 + phases[:, None])
    return x.astype(np.float32)


def sequences(b: float, phases: np.ndarray, context: int = 512) -> np.ndarray:
    t = np.arange(context)
    offset = -2 * np.pi * b * (context - 32) / 32
    x = np.sqrt(2.0) * np.cos(
        2 * np.pi * b * t[None, :] / 32 + phases[:, None] + offset
    )
    return x.reshape(-1, context // 32, 32).astype(np.float32)


def check_tokenizer(mm: torch.nn.Module, device: torch.device) -> float:
    x = torch.from_numpy(patches(5.3, np.array([0.0, 0.7]))).to(device)
    x = x.reshape(2, 1, 32).repeat(1, 2, 1)
    masks = torch.zeros_like(x)
    with torch.inference_mode():
        direct = mm.tokenizer(torch.cat([x, masks], dim=-1))
        through_forward = mm(x, masks)[0][0]
    error = float((direct - through_forward).abs().max())
    assert error < 1e-5, f"tokenizer capture mismatch: {error}"
    return error


def plane_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.linalg.svd(a @ b.T, compute_uv=False)))


def geometry(h: np.ndarray, phases: np.ndarray) -> dict[str, np.ndarray | float]:
    """Solve h(phi)=c+a*cos(phi)+b*sin(phi) from three landmarks."""
    n_phase = len(h)
    quarter = n_phase // 4
    landmarks = h[::quarter]
    h0, h90, h180, _ = landmarks
    center = (h0 + h180) / 2
    a = (h0 - h180) / 2
    b = h90 - center
    coefficients = np.column_stack([a, b])
    u, singular, vt = np.linalg.svd(coefficients, full_matrices=False)
    plane = u.T

    prediction = center + np.cos(phases)[:, None] * a + np.sin(phases)[:, None] * b
    held_out = np.ones(n_phase, dtype=bool)
    held_out[[0, quarter, 2 * quarter]] = False
    residual = np.sum((h[held_out] - prediction[held_out]) ** 2)
    variation = np.sum((h[held_out] - center) ** 2)
    harmonic_r2 = 1 - residual / (variation + 1e-30)

    _, s, _ = np.linalg.svd(h - h.mean(axis=0), full_matrices=False)
    top2_share = np.sum(s[:2] ** 2) / np.sum(s**2)
    radius = np.sqrt((np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2) / 2)
    return {
        "centers": center,
        "planes": plane,
        "radii": float(radius),
        "top2_share": float(top2_share),
        "harmonic_r2": float(harmonic_r2),
        "coordinates": (h - center) @ plane.T,
        "ellipse": singular[:, None] * vt,
        "landmarks": landmarks,
    }


def path_metrics(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    deltas = np.diff(values, axis=0)
    steps = np.linalg.norm(deltas, axis=1)
    tangents = np.sum(deltas[:-1] * deltas[1:], axis=1) / (
        steps[:-1] * steps[1:] + 1e-30
    )
    squared = np.sum(values * values, axis=1)
    distances = squared[:, None] + squared[None, :] - 2 * values @ values.T
    np.fill_diagonal(distances, np.inf)
    nearest = np.argmin(distances, axis=1)
    adjacent = np.abs(nearest - np.arange(len(values))) == 1
    return steps, tangents, float(np.mean(adjacent))


def finish(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray | float]:
    steps, tangents, adjacent = path_metrics(arrays["centers"])
    arrays["center_steps"] = steps
    arrays["center_tangents"] = tangents
    arrays["center_adjacent"] = adjacent
    landmark_paths = arrays["landmarks"].transpose(1, 0, 2)
    landmark_metrics = [path_metrics(path) for path in landmark_paths]
    arrays["landmark_tangents"] = np.asarray([m[1] for m in landmark_metrics])
    arrays["landmark_adjacent"] = np.asarray([m[2] for m in landmark_metrics])
    arrays["plane_cos"] = np.asarray(
        [plane_cosine(a, b) for a, b in pairwise(arrays["planes"])]
    )

    flat = arrays["landmarks"].reshape(-1, arrays["landmarks"].shape[-1])
    origin = flat.mean(axis=0)
    arrays["landmark_pca_origin"] = origin
    arrays["landmark_pca_basis"] = np.linalg.svd(flat - origin, full_matrices=False)[2][
        :2
    ]
    return arrays


def summarize(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "top2_share_min": float(np.min(arrays["top2_share"])),
        "top2_share_median": float(np.median(arrays["top2_share"])),
        "harmonic_r2_min": float(np.min(arrays["harmonic_r2"])),
        "harmonic_r2_median": float(np.median(arrays["harmonic_r2"])),
        "radius_median": float(np.median(arrays["radii"])),
        "center_adjacent": float(arrays["center_adjacent"]),
        "center_tangent_median": float(np.median(arrays["center_tangents"])),
        "landmark_adjacent_min": float(np.min(arrays["landmark_adjacent"])),
        "landmark_tangent_median": float(np.median(arrays["landmark_tangents"])),
        "plane_cos_median": float(np.median(arrays["plane_cos"])),
        "plane_cos_q10": float(np.quantile(arrays["plane_cos"], 0.1)),
    }


def compact(arrays: dict[str, np.ndarray], prefix: str = "") -> dict[str, np.ndarray]:
    landmarks = arrays[f"{prefix}landmarks"]
    origin = arrays[f"{prefix}landmark_pca_origin"]
    basis = arrays[f"{prefix}landmark_pca_basis"]
    arrays[f"{prefix}landmark_pca"] = (landmarks - origin) @ basis.T
    arrays[f"{prefix}center_pca"] = (arrays[f"{prefix}centers"] - origin) @ basis.T
    discard = {
        "centers",
        "planes",
        "landmarks",
        "landmark_pca_origin",
        "landmark_pca_basis",
    }
    return {
        key: value
        for key, value in arrays.items()
        if key.removeprefix(prefix) not in discard
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lo", type=float, default=0.1)
    ap.add_argument("--hi", type=float, default=15.0)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--n-phase", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--output-dir", type=Path, default=HERE.parent / "outputs")
    args = ap.parse_args(argv)
    if args.n_phase % 4 or args.n_phase < 8:
        ap.error("--n-phase must be divisible by 4 and at least 8")

    bands = np.round(np.arange(args.lo, args.hi + args.step / 2, args.step), 6)
    phases = 2 * np.pi * np.arange(args.n_phase) / args.n_phase
    np.testing.assert_allclose(
        sequences(5.3, phases)[:, -1], patches(5.3, phases), atol=1e-6
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model("timesfm", ctx=512, batch=args.batch, device=str(device))
    mm = model.model
    device = next(mm.parameters()).device
    capture_error = check_tokenizer(mm, device)
    print(f"device={device}; bands={len(bands)}; phases={args.n_phase}")
    print(f"tokenizer capture max error={capture_error:.3e}")

    tokenizer_records, last_records = [], []
    captured: list[np.ndarray] = []

    def capture_last(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h[:, -1].detach().cpu().numpy().astype(np.float64))

    handle = mm.stacked_xf[-1].register_forward_hook(capture_last)
    t0 = time.time()
    try:
        with torch.inference_mode():
            for index, band in enumerate(bands):
                x = torch.from_numpy(patches(float(band), phases)).to(device)
                masks = torch.zeros_like(x)
                embeddings = []
                for i in range(0, len(x), args.batch):
                    chunk = x[i : i + args.batch]
                    mask = masks[i : i + args.batch]
                    h = mm.tokenizer(torch.cat([chunk, mask], dim=-1))
                    embeddings.append(h.cpu().numpy().astype(np.float64))
                tokenizer_records.append(geometry(np.concatenate(embeddings), phases))

                full = torch.from_numpy(sequences(float(band), phases)).to(device)
                masks = torch.zeros_like(full)
                captured.clear()
                for i in range(0, len(full), args.batch):
                    mm(full[i : i + args.batch], masks[i : i + args.batch])
                last_records.append(geometry(np.concatenate(captured), phases))
                if (index + 1) % 25 == 0:
                    print(f"  {index + 1}/{len(bands)} bands")
    finally:
        handle.remove()

    def collect(records, prefix=""):
        arrays = finish(
            {key: np.asarray([record[key] for record in records]) for key in records[0]}
        )
        return {f"{prefix}{key}": value for key, value in arrays.items()}

    tokenizer = collect(tokenizer_records)
    last = collect(last_records, "last_")
    cross_plane_cos = np.asarray(
        [
            plane_cosine(a, b)
            for a, b in zip(tokenizer["planes"], last["last_planes"], strict=True)
        ]
    )
    summary = summarize(tokenizer)
    last_summary = summarize(
        {key.removeprefix("last_"): value for key, value in last.items()}
    )
    out = {
        "design": {
            "model": "google/timesfm-2.5-200m-pytorch",
            "tokenizer": "independent 32-sample patches; zero masks",
            "last_layer": "stacked_xf[-1] last token; 512-sample continuous context",
            "bands": [args.lo, args.hi, args.step],
            "n_phase": args.n_phase,
            "power": 1.0,
            "harmonic_fit": "landmarks 0, pi/2, pi; all other phases held out",
        },
        "tokenizer_capture_error": capture_error,
        "elapsed_s": time.time() - t0,
        "summary": summary,
        "last_summary": last_summary,
        "cross_plane_cos_median": float(np.median(cross_plane_cos)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "geometry.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(
        args.output_dir / "geometry.npz",
        bands=bands,
        phases=phases,
        cross_plane_cos=cross_plane_cos,
        **compact(tokenizer),
        **compact(last, "last_"),
    )
    print(json.dumps({"tokenizer": summary, "last_layer": last_summary}, indent=2))
    print(f"wrote {args.output_dir / 'geometry.json'} and geometry.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
