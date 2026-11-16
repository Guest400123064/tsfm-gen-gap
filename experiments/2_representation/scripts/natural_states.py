"""Cache natural-continuation last-token states for §4 geometry and readers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data  # noqa: E402

BANDS = np.round(np.arange(0.25, 15.01, 0.25), 2)
PHASES = data.phase_grid(data.N_PHASE)
CONTEXT = 512
HORIZON = 32
LAYERS = (0, 5, 10, 15, 20)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/states.npz"
    )
    args = parser.parse_args(argv)

    x, target, _, last_phases = data.pure_tone_contexts(
        BANDS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    states = backends.capture_timesfm_layers(
        model, x, layers=LAYERS, horizon=HORIZON, batch=args.batch, revin=True
    )
    payload = {
        "bands": BANDS,
        "phases": PHASES,
        "last_phases": last_phases,
        "target": target,
        "context_sha256": np.asarray([hashlib.sha256(x.tobytes()).hexdigest()]),
    }
    for layer in LAYERS:
        payload[f"p{layer}"] = states[layer].astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    metadata = {
        "model": backends.TIMESFM_ID,
        "bands": BANDS.tolist(),
        "n_phase": len(PHASES),
        "layers": list(LAYERS),
        "context": CONTEXT,
        "horizon": HORIZON,
        "context_sha256": payload["context_sha256"].item(),
        "shape": list(states[0].shape),
    }
    args.output.with_name("states.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"wrote {args.output}")
    print(f"wrote {args.output.with_name('states.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
