"""Render ``artifacts/metrics.json`` as the markdown tables the README uses.

This exists so that no metric is ever typed by hand. If a number is in the README, it
came out of this script, which read it out of a file written by an actual fitting run.

    python scripts/report.py                 # markdown to stdout
    python scripts/report.py --check README.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visual_anomaly.config import DEFAULT_PATHS


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def per_category_table(rows: list[dict]) -> str:
    header = (
        "| Category | Type | Image AUROC | Image AP | Pixel AUROC | "
        "Baseline AUROC | Precision | Recall | F1 | Fit / Calib / Test |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    lines = [header]
    for row in sorted(rows, key=lambda r: -(r.get("image_auroc") or 0)):
        counts = f"{row['n_fit_images']} / {row['n_calib_images']} / {row['n_test_images']}"
        lines.append(
            f"| `{row['category']}` | {row['group']} | {fmt(row.get('image_auroc'))} | "
            f"{fmt(row.get('image_ap'))} | {fmt(row.get('pixel_auroc'))} | "
            f"{fmt(row.get('baseline_image_auroc'))} | {fmt(row.get('precision'), 3)} | "
            f"{fmt(row.get('recall'), 3)} | {fmt(row.get('f1'), 3)} | {counts} |"
        )
    return "\n".join(lines)


def summary_table(summary: dict) -> str:
    labels = [
        ("macro_image_auroc", "Image AUROC (macro over categories)"),
        ("macro_image_ap", "Image average precision"),
        ("macro_pixel_auroc", "Pixel AUROC"),
        ("macro_baseline_image_auroc", "Baseline image AUROC (global-pooled)"),
        ("macro_auroc_gain_over_baseline", "AUROC gain from patch-level modelling"),
        ("texture_macro_image_auroc", "Image AUROC, texture categories"),
        ("object_macro_image_auroc", "Image AUROC, object categories"),
        ("macro_precision", "Precision at calibrated threshold"),
        ("macro_recall", "Recall at calibrated threshold"),
        ("macro_f1", "F1 at calibrated threshold"),
    ]
    lines = ["| Metric | Value |", "| --- | --- |"]
    for key, label in labels:
        if key in summary:
            lines.append(f"| {label} | {fmt(summary.get(key))} |")
    lines.append(f"| Categories evaluated | {summary.get('n_categories')} |")
    if summary.get("best_category"):
        lines.append(
            f"| Strongest / weakest category | "
            f"`{summary['best_category']}` / `{summary['worst_category']}` |"
        )
    return "\n".join(lines)


def provenance(manifest: dict) -> str:
    config = manifest.get("config", {})
    return (
        f"Produced by `visual_anomaly` {manifest.get('package_version')} on "
        f"{manifest.get('created_utc')} ({manifest.get('device')}, "
        f"torch {manifest.get('torch')}), backbone `{config.get('backbone')}`, "
        f"layers {config.get('layers')}, d={config.get('n_components')}, "
        f"seed {config.get('seed')}, threshold at the "
        f"{config.get('threshold_percentile')}th percentile of held-out normal images."
    )


def render(payload: dict) -> str:
    return "\n\n".join(
        [
            "### Headline",
            summary_table(payload["summary"]),
            "### Per category",
            per_category_table(payload["per_category"]),
            "### Provenance",
            provenance(payload["manifest"]),
        ]
    )


def check_readme(payload: dict, readme: Path) -> int:
    """Fail if the README quotes a 4-decimal number absent from metrics.json.

    A blunt instrument, but it catches the one mistake that would actually matter:
    a plausible-looking metric that no run ever produced.
    """
    text = readme.read_text(encoding="utf-8")
    known = set()

    def collect(node):
        if isinstance(node, dict):
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            for digits in (2, 3, 4):
                known.add(f"{float(node):.{digits}f}")

    collect(payload["summary"])
    collect(payload["per_category"])

    # Only audit numbers inside markdown tables -- prose mentions of "0.99" as a
    # threshold or a fraction are not claims about results.
    suspicious = []
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        for match in re.findall(r"\b0\.\d{3,4}\b", line):
            if match not in known:
                suspicious.append(match)

    if suspicious:
        print("README contains numbers not found in metrics.json:", file=sys.stderr)
        for value in sorted(set(suspicious)):
            print(f"  {value}", file=sys.stderr)
        return 1
    print(f"OK: every table number in {readme.name} traces to metrics.json")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_PATHS.metrics_path())
    parser.add_argument("--check", type=Path, help="verify a README against the metrics")
    args = parser.parse_args()

    if not args.metrics.exists():
        print(
            f"No metrics at {args.metrics}.\n"
            f"Run the Kaggle notebook and unpack artifacts.zip first (see docs/kaggle.md).",
            file=sys.stderr,
        )
        return 1

    payload = json.loads(args.metrics.read_text(encoding="utf-8"))
    if args.check:
        return check_readme(payload, args.check)

    print(render(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
