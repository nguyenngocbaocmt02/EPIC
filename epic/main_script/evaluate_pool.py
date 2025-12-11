from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from epic.data_schemas.reasoning import PoolOfReasoningMethod
from epic.evaluate.reports import FullReport, Report


def evaluate_pool(root_dir: Path) -> list[Report]:
    pool = PoolOfReasoningMethod(root_dir)
    reports: list[Report] = []

    for method, metrics in pool.evaluate_all():
        reports.append(Report(reasoning_config=method.reasoning_config, metrics=metrics))

    return reports


def save_reports(reports: list[Report], output_dir: Path, root_dir: Path, fmt: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = output_dir / f"pool_eval_{root_dir.name}_{timestamp}"

    full_report = FullReport(
        timestamp=datetime.now().isoformat(),
        reports=reports,
    )

    if fmt in {"json", "both"}:
        json_path = base.with_suffix(".json")
        payload = full_report.model_dump(mode="json")
        json_path.write_text(json.dumps(payload, indent=2))
        print(f"Saved: {json_path}")

    if fmt in {"markdown", "both"}:
        md_path = base.with_suffix(".md")
        md_path.write_text(full_report.to_markdown())
        print(f"Saved: {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all reasoning methods in a root directory.")
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("datasets/MATH_math_test500"),
        help="Root directory containing reasoning experiment folders",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory where evaluation reports will be stored",
    )
    parser.add_argument(
        "--format",
        choices=["json", "markdown", "both"],
        default="both",
        help="Output format for saved reports",
    )
    args = parser.parse_args()

    if not args.root_dir.exists():
        raise FileNotFoundError(f"Root directory not found: {args.root_dir}")

    print("=" * 70)
    print(f"Evaluating reasoning pool in {args.root_dir}\n")
    reports = evaluate_pool(args.root_dir)
    if not reports:
        print("No reasoning methods discovered.")
        return

    print("\n" + "=" * 70)
    save_reports(reports, args.output_dir, args.root_dir, args.format)


if __name__ == "__main__":
    main()
