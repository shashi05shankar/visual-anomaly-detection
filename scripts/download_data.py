"""Fetch or verify the MVTec AD dataset.

MVTec AD is CC BY-NC-SA 4.0 and the official download at mvtec.com sits behind a
licence acceptance form, so there is no unauthenticated direct URL to curl. Two
supported routes:

* ``--source kaggle`` -- uses the Kaggle CLI (needs ``~/.kaggle/kaggle.json``).
* manual -- download either from mvtec.com or a Kaggle mirror and unpack into
  ``data/``.

Note that you do *not* need the dataset locally at all to develop or test this repo:
fitting happens on Kaggle, where the dataset is attached as a notebook input. This
script exists for the case where you want to sanity-check a category locally.

Usage::

    python scripts/download_data.py --verify
    python scripts/download_data.py --source kaggle
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visual_anomaly.config import DEFAULT_PATHS, MVTEC_CATEGORIES
from visual_anomaly.data.dataset import available_categories

KAGGLE_DATASET = "ipythonx/mvtec-ad"

MANUAL_INSTRUCTIONS = f"""
Could not download automatically. Do it manually:

  Option A -- official (needs licence acceptance, ~4.9 GB):
    https://www.mvtec.com/company/research/datasets/mvtec-ad
    Unpack the .tar.xz so that categories land at:
      {DEFAULT_PATHS.data_dir / "mvtec_anomaly_detection"}/bottle/train/good/000.png

  Option B -- Kaggle mirror:
    pip install kaggle, put kaggle.json in ~/.kaggle/, then:
      kaggle datasets download -d {KAGGLE_DATASET} -p "{DEFAULT_PATHS.data_dir}" --unzip

  Option C -- skip it. Local tests do not need the dataset; the Kaggle notebook
    attaches it as an input and never downloads anything.
""".strip()


def verify(root: Path) -> int:
    """Report which of the 15 categories are present and well-formed."""
    found = available_categories(root)
    if not found:
        print(f"No MVTec categories found under {root}")
        print(MANUAL_INSTRUCTIONS)
        return 1

    missing = [c for c in MVTEC_CATEGORIES if c not in found]
    extra = [c for c in found if c not in MVTEC_CATEGORIES]

    print(f"MVTec root: {root}")
    print(f"Found {len(found)}/{len(MVTEC_CATEGORIES)} expected categories")
    for category in found:
        n_train = len(list((root / category / "train" / "good").glob("*.png")))
        n_test = len(list((root / category / "test").rglob("*.png")))
        has_gt = (root / category / "ground_truth").is_dir()
        gt_note = "" if has_gt else "  [!] no ground_truth/ -- pixel AUROC unavailable"
        print(f"  {category:<12} train/good={n_train:<4} test={n_test:<4}{gt_note}")
    if missing:
        print(f"Missing: {', '.join(missing)}")
    if extra:
        print(f"Unexpected extra category dirs: {', '.join(extra)}")
    return 0 if not missing else 1


def download_via_kaggle(dest: Path) -> int:
    if shutil.which("kaggle") is None:
        print("kaggle CLI not on PATH.")
        print(MANUAL_INSTRUCTIONS)
        return 1
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest), "--unzip"]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(MANUAL_INSTRUCTIONS)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["kaggle"], help="download route")
    parser.add_argument("--verify", action="store_true", help="check an existing download")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PATHS.data_dir)
    args = parser.parse_args()

    if args.source == "kaggle":
        code = download_via_kaggle(args.data_dir)
        if code != 0:
            return code

    paths = type(DEFAULT_PATHS)(data_dir=args.data_dir, artifacts_dir=DEFAULT_PATHS.artifacts_dir)
    return verify(paths.mvtec_root())


if __name__ == "__main__":
    raise SystemExit(main())
