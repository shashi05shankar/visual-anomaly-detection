"""Directory walking, label assignment, mask pairing, calibration split."""

from __future__ import annotations

from pathlib import Path

import pytest

from visual_anomaly.data.dataset import (
    ANOMALOUS_LABEL,
    NORMAL_LABEL,
    DatasetLayoutError,
    ImageRecord,
    available_categories,
    load_test_split,
    load_train_split,
    split_fit_calibration,
    summarise,
)

pytestmark = pytest.mark.unit


def test_available_categories_finds_the_synthetic_category(synthetic_root: Path):
    assert available_categories(synthetic_root) == ["widget"]


def test_available_categories_ignores_dirs_without_train_good(synthetic_root: Path, tmp_path: Path):
    (tmp_path / "readme_stuff").mkdir()
    (tmp_path / "licence.txt").write_text("not a category", encoding="utf-8")
    assert available_categories(tmp_path) == []


def test_train_split_is_all_normal(synthetic_root: Path, synthetic_category: str):
    records = load_train_split(synthetic_root, synthetic_category)
    assert len(records) == 24
    assert {r.label for r in records} == {NORMAL_LABEL}
    assert {r.defect_type for r in records} == {"good"}
    assert all(r.mask_path is None for r in records)


def test_train_split_is_sorted_and_reproducible(synthetic_root: Path, synthetic_category: str):
    first = load_train_split(synthetic_root, synthetic_category)
    second = load_train_split(synthetic_root, synthetic_category)
    assert [r.path for r in first] == [r.path for r in second]
    assert [r.path.name for r in first] == sorted(r.path.name for r in first)


def test_test_split_labels_and_masks(synthetic_root: Path, synthetic_category: str):
    records = load_test_split(synthetic_root, synthetic_category)
    assert len(records) == 12

    normals = [r for r in records if r.label == NORMAL_LABEL]
    anomalies = [r for r in records if r.label == ANOMALOUS_LABEL]
    assert len(normals) == 6
    assert len(anomalies) == 6

    # Normal images have no mask file in MVTec; defective ones must be paired up.
    assert all(r.mask_path is None for r in normals)
    assert all(r.mask_path is not None and r.mask_path.exists() for r in anomalies)
    assert all(r.defect_type == "scratch" for r in anomalies)


def test_test_split_puts_good_first(synthetic_root: Path, synthetic_category: str):
    records = load_test_split(synthetic_root, synthetic_category)
    assert records[0].defect_type == "good"


def test_missing_category_raises(synthetic_root: Path):
    with pytest.raises(DatasetLayoutError):
        load_train_split(synthetic_root, "does_not_exist")
    with pytest.raises(DatasetLayoutError):
        load_test_split(synthetic_root, "does_not_exist")


def _records(n: int) -> list[ImageRecord]:
    return [ImageRecord(Path(f"{i:03d}.png"), NORMAL_LABEL, "good") for i in range(n)]


def test_calibration_split_is_disjoint_and_complete():
    records = _records(100)
    fit, calib = split_fit_calibration(records, calib_fraction=0.1, seed=42)

    assert len(calib) == 10
    assert len(fit) == 90
    fit_paths = {r.path for r in fit}
    calib_paths = {r.path for r in calib}
    assert fit_paths.isdisjoint(calib_paths)
    assert fit_paths | calib_paths == {r.path for r in records}


def test_calibration_split_is_deterministic_for_a_seed():
    records = _records(50)
    a_fit, a_calib = split_fit_calibration(records, 0.2, seed=7)
    b_fit, b_calib = split_fit_calibration(records, 0.2, seed=7)
    assert [r.path for r in a_calib] == [r.path for r in b_calib]
    assert [r.path for r in a_fit] == [r.path for r in b_fit]

    _, other_calib = split_fit_calibration(records, 0.2, seed=8)
    assert [r.path for r in a_calib] != [r.path for r in other_calib]


def test_calibration_split_never_empties_either_side():
    # 3 images at 10% rounds to 0 calibration images; clamp to 1 instead.
    fit, calib = split_fit_calibration(_records(3), calib_fraction=0.1, seed=0)
    assert len(calib) == 1
    assert len(fit) == 2

    # And a huge fraction must still leave something to fit on.
    fit, calib = split_fit_calibration(_records(4), calib_fraction=0.99, seed=0)
    assert len(fit) == 1
    assert len(calib) == 3


def test_calibration_split_rejects_bad_input():
    with pytest.raises(ValueError):
        split_fit_calibration(_records(10), calib_fraction=1.0, seed=0)
    with pytest.raises(ValueError):
        split_fit_calibration(_records(1), calib_fraction=0.1, seed=0)


def test_summarise_counts(synthetic_root: Path, synthetic_category: str):
    counts = summarise(load_test_split(synthetic_root, synthetic_category))
    assert counts["good"] == 6
    assert counts["scratch"] == 6
    assert counts["_normal"] == 6
    assert counts["_anomalous"] == 6
    assert counts["_total"] == 12
