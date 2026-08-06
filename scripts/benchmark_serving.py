"""Measure CPU serving latency and artifact packing efficiency against real artifacts.

Writes ``artifacts/serving_benchmark.json`` so the numbers are quotable from a saved
file rather than from a terminal that has scrolled away -- same rule as metrics.json.

    python scripts/benchmark_serving.py
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from visual_anomaly import __version__
from visual_anomaly.api.service import AnomalyService
from visual_anomaly.config import DEFAULT_CONFIG, Paths
from visual_anomaly.models.padim import PadimModel

WARMUP = 3
RUNS = 30


def measure_latency(service: AnomalyService, category: str, image: Image.Image) -> dict:
    """End-to-end single-image latency: preprocess, embed, score, threshold."""
    for _ in range(WARMUP):
        service.predict(image, category, include_heatmap=False)

    samples = []
    for _ in range(RUNS):
        started = time.perf_counter()
        service.predict(image, category, include_heatmap=False)
        samples.append((time.perf_counter() - started) * 1000.0)

    samples.sort()
    return {
        "runs": RUNS,
        "mean_ms": round(statistics.mean(samples), 2),
        "median_ms": round(statistics.median(samples), 2),
        "p95_ms": round(samples[int(0.95 * len(samples)) - 1], 2),
        "min_ms": round(samples[0], 2),
        "max_ms": round(samples[-1], 2),
        "throughput_images_per_sec": round(1000.0 / statistics.mean(samples), 1),
    }


def measure_packing(model_path: Path, tmp_dir: Path) -> dict:
    """Packed lower-triangle storage vs the dense (P, d, d) array it replaces."""
    model = PadimModel.load(model_path, DEFAULT_CONFIG)
    packed_bytes = model_path.stat().st_size

    tmp_dir.mkdir(parents=True, exist_ok=True)
    dense_path = tmp_dir / "dense_reference.npz"
    np.savez(
        dense_path,
        mu=model.mu.astype(np.float32),
        chol=model.chol.astype(np.float32),  # full dense (P, d, d)
        channel_idx=model.channel_idx,
        threshold=np.float64(model.threshold),
    )
    dense_bytes = dense_path.stat().st_size
    dense_path.unlink()

    return {
        "packed_bytes": packed_bytes,
        "dense_bytes": dense_bytes,
        "packed_mb": round(packed_bytes / 1e6, 2),
        "dense_mb": round(dense_bytes / 1e6, 2),
        "reduction_factor": round(dense_bytes / packed_bytes, 2),
        "n_positions": model.n_positions,
        "n_components": model.n_components,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=Paths().artifacts_dir)
    parser.add_argument("--category", default=None, help="defaults to the first available")
    args = parser.parse_args()

    paths = Paths(artifacts_dir=args.artifacts_dir)
    service = AnomalyService(paths=paths, config=DEFAULT_CONFIG)
    try:
        categories = service.available_categories()
        if not categories:
            print(f"No artifacts in {paths.artifacts_dir}; see docs/kaggle.md", file=sys.stderr)
            return 1
        category = args.category or categories[0]

        rng = np.random.default_rng(0)
        image = Image.fromarray(rng.integers(0, 255, (900, 900, 3), dtype=np.uint8))

        print(f"benchmarking on {category} ({len(categories)} categories available)")
        latency = measure_latency(service, category, image)
        packing = measure_packing(paths.model_path(category), args.artifacts_dir / "_tmp")

        model_files = sorted(args.artifacts_dir.rglob("model.npz"))
        bundle_bytes = sum(p.stat().st_size for p in args.artifacts_dir.rglob("*") if p.is_file())

        payload = {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "package_version": __version__,
            "device": "cpu",
            "torch": torch.__version__,
            "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine(),
            "benchmark_category": category,
            "latency_single_image": latency,
            "artifact_packing": packing,
            "bundle": {
                "n_categories": len(model_files),
                "models_mb": round(sum(p.stat().st_size for p in model_files) / 1e6, 1),
                "total_mb": round(bundle_bytes / 1e6, 1),
            },
        }

        out = args.artifacts_dir / "serving_benchmark.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        print(json.dumps(payload, indent=2))
        print(f"\nwritten -> {out}")
        return 0
    finally:
        service.close()


if __name__ == "__main__":
    raise SystemExit(main())
