from __future__ import annotations

import argparse
import textwrap
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
from tqdm import tqdm
from epic.data_schemas.aggregators import (
    AggregatorConfig,
    AggregatorTypes,
    STANDARD_AGGREGATORS,
    get_aggregator,
)
from epic.data_schemas.question_response import EnrichedItem
from epic.data_schemas.reasoning import ReasoningMethod
from epic.router.analysis.strategy import AggregatorProbabilityStrategy

def _load_items(config_path: Path, aggregator: AggregatorTypes) -> Tuple[ReasoningMethod, List[EnrichedItem]]:
    method = ReasoningMethod.from_config_path(
        config_path=config_path,
        aggregator_type=aggregator,
    )
    if method.record_path is None:
        raise ValueError("ReasoningMethod must include a record_path to load items.")
    items = list(EnrichedItem.iter_jsonl_items(method.record_path))
    return method, items


def _actual_accuracy_curve(
    item: EnrichedItem,
    aggregator: AggregatorTypes,
    ns: Sequence[int],
    *,
    trials: int = 100,
) -> List[float]:
    config = AggregatorConfig(aggregator_type=aggregator, params={})
    accuracy: List[float] = []
    for n in ns:
        successes = 0
        attempts = 0
        for _ in range(trials):
            limited = item.limit_outputs(n, uncertain=True)
            result = get_aggregator(config).aggregate(limited)
            successes += 1 if result.selected_output.is_correct else 0
            attempts += 1
        accuracy.append(successes / attempts if attempts else float("nan"))
    return accuracy

def _plot_question(
    *,
    output_dir: Path,
    method: ReasoningMethod,
    aggregator: AggregatorTypes,
    question_index: int,
    item: EnrichedItem,
    ns: Sequence[int],
    bounds: Sequence[float],
    actual: Sequence[float],
    branch: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if aggregator == AggregatorTypes.MAJORITY_VOTE:
        ns = ns[0:40]
        bounds = bounds[0:40]
        actual = actual[0:40]
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",     # Computer Modern
        "mathtext.rm": "serif",
        "font.size": 20,
    })

    plt.figure(figsize=(8, 4))
    plt.plot(ns, actual, label=r"Actual accuracy", marker="o")
    plt.plot(ns, bounds, label=r"Bound", linestyle="--")
    plt.ylim(-0.05, 1.05)
    plt.xlabel(r"Number of samples ($N$)")
    plt.ylabel(r"Probability")

    # Title if needed
    # plt.title(
    #     textwrap.fill(
    #         rf"{method.method.upper()} ({aggregator.value}) -- Question {question_index} -- {branch}",
    #         width=80,
    #     )
    # )

    plt.legend() 
    plt.xticks() 
    plt.yticks() 

    plt.tight_layout()
    png_file = output_dir / f"q{question_index+1:04d}_{aggregator.value}.png"
    pdf_file = output_dir / f"q{question_index+1:04d}_{aggregator.value}.pdf"

    plt.savefig(png_file, dpi=500)
    plt.savefig(pdf_file)
    plt.close()



def evaluate_bounds(
    config_path: Path,
    output_dir: Path,
    aggregators: Sequence[AggregatorTypes],
    max_questions: int | None,
    max_samples: int | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for aggregator in aggregators:
        method, items = _load_items(config_path, aggregator)

        agg_dir = output_dir / aggregator.value
        agg_dir.mkdir(parents=True, exist_ok=True)

        branch_counts: Dict[str, int] = {"lower": 0, "upper": 0, "undetermined": 0}
        processed = 0
        strategy = AggregatorProbabilityStrategy(aggregator)

        max_iter = max_questions if max_questions is not None else len(items)

        for question_index, item in tqdm(
            enumerate(items),
            total=max_iter,
            desc=f"{aggregator.value}",
            unit="q"
        ):
            if max_questions is not None and question_index >= max_questions:
                break

            processed += 1

            stats = strategy.compute_statistics(item)
            available_outputs = len(item.output)
            max_n = available_outputs if max_samples is None else min(available_outputs, max_samples)
            ns = list(range(1, max_n + 1))

            curve = strategy.bound_curve(stats, ns)
            bounds, branch = curve.values, curve.branch

            branch_counts[branch] = branch_counts.get(branch, 0) + 1

            actual = _actual_accuracy_curve(item, aggregator, ns)

            _plot_question(
                output_dir=agg_dir,
                method=method,
                aggregator=aggregator,
                question_index=question_index,
                item=item,
                ns=ns,
                bounds=bounds,
                actual=actual,
                branch=branch,
            )

        summary_lines = [
            f"Aggregator: {aggregator.value}",
            f"Total questions processed: {processed}",
            "Branch counts:",
        ]
        for key, value in branch_counts.items():
            summary_lines.append(f"  {key}: {value}")

        (agg_dir / "summary.txt").write_text("\n".join(summary_lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate theoretical bounds versus empirical accuracy for a configuration."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default="datasets/MATH_math_train/group_20251011_085049/config_enriched.json",
        help="Path to config_enriched.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/bounds"),
        help="Directory where plots and summaries will be stored.",
    )
    parser.add_argument(
        "--aggregators",
        nargs="+",  # means one or more values
        choices=[agg.value for agg in AggregatorTypes],
        default=STANDARD_AGGREGATORS,#["prm_min_max"],
        help="Subset of aggregators to evaluate. Defaults to standard aggregators.",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=500,
        help="Optional limit on the number of questions to process.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=80,
        help="Optional limit on the number of samples N to evaluate per question.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if args.aggregators:
        aggregators = [AggregatorTypes(value) for value in args.aggregators]
    else:
        aggregators = STANDARD_AGGREGATORS
    evaluate_bounds(
        config_path=config_path,
        output_dir=args.output_dir,
        aggregators=aggregators,
        max_questions=args.max_questions,
        max_samples=args.max_samples,
    )

if __name__ == "__main__":
    main()
