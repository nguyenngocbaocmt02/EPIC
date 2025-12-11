from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Sequence

from epic.data_schemas.aggregators import AggregatorTypes as AggregatorTypes
from epic.data_schemas.reasoning import ReasoningMethod
from epic.evaluate.reports import FullReport as FullReport
from epic.evaluate.reports import Report as Report

STANDARD_N_VALUES: Sequence[int] = (1, 2, 4, 8, 16)


def get_standard_aggregators() -> list[AggregatorTypes]:
    return [agg for agg in AggregatorTypes if agg != AggregatorTypes.PARAMETERIZED_GT]


def evaluate_config(config_path: Path) -> list[Report]:
    reports: list[Report] = []

    with config_path.open("r", encoding="utf-8") as f:
        config_data = json.load(f)
    max_samples = config_data.get("N")
    if max_samples is not None:
        n_values = [n for n in STANDARD_N_VALUES if n <= max_samples]
        if not n_values:
            n_values = [max_samples]
    else:
        n_values = list(STANDARD_N_VALUES)

    aggregators = get_standard_aggregators()
    total = len(aggregators) * len(n_values)
    step = 0

    for aggregator in aggregators:
        for n in n_values:
            step += 1
            print(f"[{step}/{total}] Evaluating {aggregator.value} with N={n}...")
            method = ReasoningMethod.from_config_path(
                config_path=config_path,
                aggregator_type=aggregator,
                effective_samples=n,
            )
            metrics = method.evaluate()
            reports.append(Report(reasoning_config=method.reasoning_config, metrics=metrics))

    return reports


def save_reports(
    reports: list[Report],
    config_path: Path,
    output_dir: Path,
    fmt: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = output_dir / f"config_eval_{config_path.stem}_{timestamp}"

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a single reasoning config across standard aggregators and N values."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default="datasets/MATH_math_test500/group_20251013_111141_be343789/config_enriched.json",
        help="Path to the reasoning config JSON file.",
    )
    parser.add_argument(
        "--format",
        choices=["json", "markdown", "both"],
        default="both",
        help="Output format for saved reports.",
    )
    args = parser.parse_args()

    print("=" * 70)
    print(f"Evaluating config {args.config}\n")
    reports = evaluate_config(args.config)
    print("\n" + "=" * 70)
    save_reports(reports, args.config, Path("results"), args.format)
