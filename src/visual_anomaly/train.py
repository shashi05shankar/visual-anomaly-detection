"""Fit, calibrate, evaluate and save -- one entrypoint, identical locally and on Kaggle.

Run it locally against a synthetic or partial dataset to check the plumbing; run it on
a Kaggle GPU against the full MVTec AD to produce the artifacts the README quotes.
The only difference between the two is ``--device`` and how long it takes.

    python -m visual_anomaly.train --categories all --device cuda

``metrics.json`` is rewritten after every category, so a session that dies at category
12 still leaves usable results for the first 11 rather than nothing.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from visual_anomaly import __version__
from visual_anomaly.config import DEFAULT_CONFIG, MVTEC_CATEGORIES, PadimConfig, Paths
from visual_anomaly.data.dataset import (
    available_categories,
    load_test_split,
    load_train_split,
    split_fit_calibration,
)
from visual_anomaly.data.transforms import load_image, to_display_array
from visual_anomaly.eval.evaluate import aggregate, evaluate_category
from visual_anomaly.features.extractor import FeatureExtractor, resolve_device
from visual_anomaly.models.baseline import fit_baseline
from visual_anomaly.models.padim import fit
from visual_anomaly.viz import overlay_heatmap, side_by_side

N_SAMPLE_IMAGES = 2


def _free(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def save_samples(
    category: str,
    records: list,
    scores: np.ndarray,
    maps: np.ndarray,
    threshold: float,
    transform,
    out_dir: Path,
) -> list[str]:
    """Write side-by-side original/overlay panels for the most confident detections.

    Highest-scoring defects, not random ones: these are illustrations for the README,
    and the honest caption is "here is what a confident detection looks like". The
    per-category AUROC in the same document is what reports typical behaviour.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    anomalous = [i for i, r in enumerate(records) if r.is_anomalous]
    if not anomalous:
        return []

    chosen = sorted(anomalous, key=lambda i: -scores[i])[:N_SAMPLE_IMAGES]
    written: list[str] = []
    for rank, index in enumerate(chosen):
        record = records[index]
        base = to_display_array(transform(load_image(record.path)))
        panel = side_by_side(base, overlay_heatmap(base, maps[index], threshold))
        name = f"{category}_{record.defect_type}_{rank}.png"
        Image.fromarray(panel).save(out_dir / name)
        written.append(name)
    return written


def fit_category(
    category: str,
    extractor: FeatureExtractor,
    config: PadimConfig,
    paths: Paths,
    write_samples: bool = True,
) -> dict:
    """Fit, calibrate, evaluate and persist a single category."""
    started = time.time()
    root = paths.mvtec_root()

    train_records = load_train_split(root, category)
    fit_records, calib_records = split_fit_calibration(
        train_records, config.calib_fraction, config.seed
    )
    test_records = load_test_split(root, category)

    print(
        f"  {len(fit_records)} fit / {len(calib_records)} calib / {len(test_records)} test images",
        flush=True,
    )

    fit_embeddings = extractor.embed_records(fit_records)
    calib_embeddings = extractor.embed_records(calib_records)
    test_embeddings = extractor.embed_records(test_records)

    model = fit(fit_embeddings, config)
    model.calibrate(calib_embeddings)

    baseline = fit_baseline(fit_embeddings, config)
    baseline.calibrate(calib_embeddings)

    row = evaluate_category(category, model, test_embeddings, test_records, config, baseline)

    model.save(paths.model_path(category))
    baseline.save(paths.artifacts_dir / category / "baseline.npz")

    if write_samples:
        scores, maps = model.predict(test_embeddings)
        row["samples"] = save_samples(
            category,
            test_records,
            scores.detach().cpu().numpy(),
            maps.detach().cpu().numpy(),
            model.threshold,
            extractor.transform,
            paths.samples_dir(),
        )

    row["fit_seconds"] = round(time.time() - started, 1)
    del fit_embeddings, calib_embeddings, test_embeddings
    _free(extractor.device)
    return row


def build_manifest(config: PadimConfig, device: torch.device, categories: list[str]) -> dict:
    return {
        "package_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "device": str(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "categories": categories,
        "config": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in config.to_dict().items()
        },
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(
    categories: list[str],
    config: PadimConfig = DEFAULT_CONFIG,
    paths: Paths = Paths(),
    device: str | None = None,
    pretrained: bool = True,
    write_samples: bool = True,
) -> dict:
    resolved = resolve_device(device)
    print(f"device={resolved}  categories={len(categories)}  d={config.n_components}", flush=True)

    write_json(paths.manifest_path(), build_manifest(config, resolved, categories))

    rows: list[dict] = []
    with FeatureExtractor(config, device=resolved, pretrained=pretrained) as extractor:
        for position, category in enumerate(categories, start=1):
            print(f"[{position}/{len(categories)}] {category}", flush=True)
            rows.append(fit_category(category, extractor, config, paths, write_samples))
            auroc = rows[-1]["image_auroc"]
            pixel = rows[-1]["pixel_auroc"]
            print(
                f"  image AUROC={auroc if auroc is None else round(auroc, 4)}  "
                f"pixel AUROC={pixel if pixel is None else round(pixel, 4)}  "
                f"({rows[-1]['fit_seconds']}s)",
                flush=True,
            )
            # Rewritten every category so a killed session still yields partial results.
            write_json(
                paths.metrics_path(),
                {
                    "manifest": build_manifest(config, resolved, categories),
                    "per_category": rows,
                    "summary": aggregate(rows),
                },
            )

    payload = json.loads(paths.metrics_path().read_text(encoding="utf-8"))
    summary = payload["summary"]
    print("\n--- summary ---")
    for key in ("macro_image_auroc", "macro_pixel_auroc", "macro_baseline_image_auroc"):
        value = summary.get(key)
        print(f"  {key}: {value if value is None else round(value, 4)}")
    print(f"  artifacts -> {paths.artifacts_dir}")
    return payload


def resolve_categories(requested: list[str], paths: Paths) -> list[str]:
    present = available_categories(paths.mvtec_root())
    if not present:
        raise SystemExit(
            f"No MVTec categories under {paths.mvtec_root()}.\n"
            f"Run: python scripts/download_data.py --verify"
        )
    if requested == ["all"]:
        chosen = [c for c in MVTEC_CATEGORIES if c in present]
        return chosen or present

    missing = [c for c in requested if c not in present]
    if missing:
        raise SystemExit(f"Not found under {paths.mvtec_root()}: {', '.join(missing)}")
    return requested


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="+", default=["all"])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--device", default=None, help="cuda, cpu; default auto-detects")
    parser.add_argument("--n-components", type=int, default=DEFAULT_CONFIG.n_components)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.batch_size)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument("--no-samples", action="store_true", help="skip sample PNGs")
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="untrained backbone; smoke-testing only, never for reported numbers",
    )
    args = parser.parse_args(argv)

    from dataclasses import replace

    config = replace(
        DEFAULT_CONFIG,
        n_components=args.n_components,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    defaults = Paths()
    paths = Paths(
        data_dir=args.data_dir or defaults.data_dir,
        artifacts_dir=args.artifacts_dir or defaults.artifacts_dir,
    )

    if args.random_weights:
        print("WARNING: random backbone weights. Results are not reportable.", file=sys.stderr)

    run(
        categories=resolve_categories(args.categories, paths),
        config=config,
        paths=paths,
        device=args.device,
        pretrained=not args.random_weights,
        write_samples=not args.no_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
