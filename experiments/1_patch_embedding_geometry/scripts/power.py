"""Measure tokenizer harmonic geometry as input power changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from run import geometry, load_model, patches, plane_cosine

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bands",
        type=float,
        nargs="+",
        default=[1, 4, 4.5, 5, 5.3, 7, 8, 11, 15],
    )
    ap.add_argument("--n-phase", type=int, default=32)
    ap.add_argument("--n-power", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--output-dir", type=Path, default=HERE.parent / "outputs")
    args = ap.parse_args(argv)

    bands = np.asarray(args.bands)
    powers = np.logspace(-4, 2, args.n_power)
    phases = 2 * np.pi * np.arange(args.n_phase) / args.n_phase
    reference = int(np.argmin(np.abs(powers - 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model("timesfm", ctx=512, batch=args.batch, device=str(device))
    mm = model.model
    device = next(mm.parameters()).device

    radii, center_norms, harmonic_r2, top2_share, planes = [], [], [], [], []
    with torch.inference_mode():
        for band in bands:
            band_radii, band_centers, band_r2, band_share, band_planes = (
                [] for _ in range(5)
            )
            for power in powers:
                x = patches(float(band), phases) * np.sqrt(power)
                x = torch.from_numpy(x.astype(np.float32)).to(device)
                masks = torch.zeros_like(x)
                embeddings = []
                for i in range(0, len(x), args.batch):
                    chunk = x[i : i + args.batch]
                    mask = masks[i : i + args.batch]
                    h = mm.tokenizer(torch.cat([chunk, mask], -1))
                    embeddings.append(h.cpu().numpy().astype(np.float64))
                result = geometry(np.concatenate(embeddings), phases)
                band_radii.append(result["radii"])
                band_centers.append(np.linalg.norm(result["centers"]))
                band_r2.append(result["harmonic_r2"])
                band_share.append(result["top2_share"])
                band_planes.append(result["planes"])
            radii.append(band_radii)
            center_norms.append(band_centers)
            harmonic_r2.append(band_r2)
            top2_share.append(band_share)
            planes.append(band_planes)
            print(f"finished b={band:g}")

    radii = np.asarray(radii)
    center_norms = np.asarray(center_norms)
    harmonic_r2 = np.asarray(harmonic_r2)
    top2_share = np.asarray(top2_share)
    planes = np.asarray(planes)
    plane_cos = np.asarray(
        [[plane_cosine(group[reference], plane) for plane in group] for group in planes]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "power.npz",
        bands=bands,
        powers=powers,
        radii=radii,
        center_norms=center_norms,
        harmonic_r2=harmonic_r2,
        top2_share=top2_share,
        plane_cos=plane_cos,
    )
    result = {
        "design": {
            "layer": "tokenizer",
            "powers": [float(powers[0]), float(powers[-1]), args.n_power],
            "power_definition": "P = amplitude^2 / 2",
            "bands": bands.tolist(),
            "n_phase": args.n_phase,
        },
        "per_band": {},
    }
    for i, band in enumerate(bands):
        result["per_band"][f"{band:g}"] = {
            "radius_loglog_slope": float(
                np.polyfit(np.log(powers), np.log(radii[i]), 1)[0]
            ),
            "center_norm_at_unit_power": float(center_norms[i, reference]),
            "radius_at_unit_power": float(radii[i, reference]),
            "plane_cos_min": float(plane_cos[i].min()),
            "harmonic_r2_min": float(harmonic_r2[i].min()),
        }
    (args.output_dir / "power.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["per_band"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
