"""Walk the MVTec AD directory layout into flat, sorted lists of records.

MVTec ships one directory per category::

    <category>/
        train/good/000.png            <- normal only, this is all we fit on
        test/good/000.png             <- normal test images
        test/<defect_type>/000.png    <- defective test images
        ground_truth/<defect_type>/000_mask.png

There is no ``ground_truth`` entry for ``test/good`` -- a normal image's mask is
all-zero by definition, and :func:`load_mask` synthesises it rather than requiring
the file to exist.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")

NORMAL_LABEL = 0
ANOMALOUS_LABEL = 1

GOOD = "good"


@dataclass(frozen=True)
class ImageRecord:
    """One image plus everything known about it before any model runs."""

    path: Path
    label: int
    defect_type: str
    mask_path: Path | None = None

    @property
    def is_anomalous(self) -> bool:
        return self.label == ANOMALOUS_LABEL


class DatasetLayoutError(FileNotFoundError):
    """Raised when a category directory is missing or does not look like MVTec."""


def _sorted_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def available_categories(root: Path) -> list[str]:
    """Category names actually present under ``root``, sorted.

    A directory counts as a category only if it has a ``train/good`` -- this filters
    out the licence files and stray folders that Kaggle mirrors tend to include.
    """
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir() if (d / "train" / GOOD).is_dir())


def load_train_split(root: Path, category: str) -> list[ImageRecord]:
    """Normal images only. This is the entire fitting set."""
    good_dir = root / category / "train" / GOOD
    paths = _sorted_images(good_dir)
    if not paths:
        raise DatasetLayoutError(f"no training images under {good_dir}")
    return [ImageRecord(p, NORMAL_LABEL, GOOD) for p in paths]


def load_test_split(root: Path, category: str) -> list[ImageRecord]:
    """Normal and defective test images, with pixel masks where they exist.

    Defect subdirectories are visited in sorted order with ``good`` first, so the
    record order is reproducible across machines and runs.
    """
    test_dir = root / category / "test"
    if not test_dir.is_dir():
        raise DatasetLayoutError(f"no test directory at {test_dir}")

    gt_dir = root / category / "ground_truth"
    defect_types = sorted(d.name for d in test_dir.iterdir() if d.is_dir())
    # `good` first so index 0 is always a normal image; the rest alphabetical.
    defect_types.sort(key=lambda name: (name != GOOD, name))

    records: list[ImageRecord] = []
    for defect_type in defect_types:
        is_good = defect_type == GOOD
        for path in _sorted_images(test_dir / defect_type):
            mask_path = None
            if not is_good:
                candidate = gt_dir / defect_type / f"{path.stem}_mask{path.suffix}"
                if not candidate.exists():
                    candidate = gt_dir / defect_type / f"{path.stem}_mask.png"
                mask_path = candidate if candidate.exists() else None
            records.append(
                ImageRecord(
                    path=path,
                    label=NORMAL_LABEL if is_good else ANOMALOUS_LABEL,
                    defect_type=defect_type,
                    mask_path=mask_path,
                )
            )

    if not records:
        raise DatasetLayoutError(f"no test images under {test_dir}")
    return records


def split_fit_calibration(
    records: list[ImageRecord],
    calib_fraction: float,
    seed: int,
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """Split normal training images into (fit, calibration).

    The calibration images are excluded from the Gaussian fit so the operating
    threshold is set on scores from images the model has never seen. Reusing the fit
    images here would understate normal-image scores and yield a threshold that is
    too tight, inflating recall at the cost of precision in a way the test set would
    not reveal until deployment.

    Always leaves at least one image on each side, so tiny categories still work.
    """
    if not 0.0 <= calib_fraction < 1.0:
        raise ValueError(f"calib_fraction must be in [0, 1), got {calib_fraction}")
    if len(records) < 2:
        raise ValueError("need at least 2 training images to hold out a calibration split")

    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)

    n_calib = round(len(shuffled) * calib_fraction)
    n_calib = max(1, min(n_calib, len(shuffled) - 1))
    return shuffled[n_calib:], shuffled[:n_calib]


def summarise(records: list[ImageRecord]) -> dict[str, int]:
    """Counts per defect type plus normal/anomalous totals, for logging and metrics."""
    counts: dict[str, int] = {}
    for record in records:
        counts[record.defect_type] = counts.get(record.defect_type, 0) + 1
    counts["_normal"] = sum(1 for r in records if not r.is_anomalous)
    counts["_anomalous"] = sum(1 for r in records if r.is_anomalous)
    counts["_total"] = len(records)
    return counts
