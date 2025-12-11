from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import math

from epic.data_schemas.question_response import EnrichedItem
from epic.data_schemas.reasoning import PoolOfReasoningMethod, ReasoningMethod
from epic.router.analysis.strategy import AggregatorProbabilityStrategy
from epic.router.dataset.structures import MethodQuestionStats, QuestionRecord, RouterDataset
from tqdm import tqdm

def stable_question_identifier(item: EnrichedItem, index: int) -> str:
    digest = hashlib.sha1(item.question.encode("utf-8")).hexdigest()[:12]
    return f"{index:06d}:{digest}"


@dataclass
class RouterDatasetBuilder:
    root_dir: Path
    lambda_tradeoff: float = 0.5
    save_dataset_folder: Path | None = None
    num_uncertain_trials: int = 100

    def __post_init__(self) -> None:
        if self.num_uncertain_trials <= 0:
            raise ValueError("num_uncertain_trials must be positive.")
        self.root_dir = Path(self.root_dir)
        self.save_dataset_folder = Path(".router_dataset_cache")
        self.save_dataset_folder.mkdir(parents=True, exist_ok=True)

    def build(self) -> RouterDataset:
        cache_path = self._cache_path()
        if cache_path.exists():
            dataset = RouterDataset.model_validate_json(cache_path.read_text())
        else:
            dataset = self._materialise_dataset()
            cache_path.write_text(dataset.model_dump_json(indent=2))

        dataset.apply_tradeoff(self.lambda_tradeoff)
        return dataset

    def _cache_path(self) -> Path:
        return self.save_dataset_folder / f"router_dataset_{self.root_dir.name}_{self.num_uncertain_trials}.json"

    def _materialise_dataset(self) -> RouterDataset:
        reasoning_methods = PoolOfReasoningMethod(self.root_dir)

        question_records: dict[str, QuestionRecord] = {}
        cost_cache: dict[str, list[tuple[int, float]]] = defaultdict(list)
        probability_strategies: dict[int, AggregatorProbabilityStrategy] = {}

        for index, reasoning_method in enumerate(reasoning_methods.methods):
            tqdm_method = tqdm(
                total=None,
                desc=f"[{index}] Loading {reasoning_method.method} ({reasoning_method.record_path.name})",
                unit="item",
            )
            probability_strategies[index] = AggregatorProbabilityStrategy(reasoning_method.aggregator_type)

            for idx, original_item in enumerate(EnrichedItem.iter_jsonl_items(reasoning_method.record_path)):
                tqdm_method.update()
                question_id = stable_question_identifier(original_item, idx)
                record = question_records.get(question_id)
                if record is None:
                    record = QuestionRecord(
                        question_id=question_id,
                        prompt=original_item.question,
                        ground_truth=original_item.groundtruth,
                        method_stats={},
                        best_method_index=None,
                    )
                    question_records[question_id] = record

                num_outputs = reasoning_method.N or len(original_item.output)
                num_outputs = max(num_outputs, 1)

                successes = 0.0
                accumulated_cost = 0.0
                for _ in range(self.num_uncertain_trials):
                    limited_item = original_item.limit_outputs(num_outputs, uncertain=True)
                    result = reasoning_method.agg.aggregate(limited_item)
                    selected = result.selected_output
                    if selected is not None and getattr(selected, "is_correct", False):
                        successes += 1.0
                    accumulated_cost += limited_item.token_usage

                accuracy = successes / self.num_uncertain_trials
                cost = accumulated_cost / self.num_uncertain_trials

                cost_cache[question_id].append((index, cost))
                strategy = probability_strategies[index]
                stats = strategy.compute_statistics(original_item)
                estimate = strategy.estimate_probability(stats, reasoning_method.N).value

                record.method_stats[index] = MethodQuestionStats(
                    accuracy=accuracy,
                    cost=cost,
                    utility=0.0,
                    probability_target=estimate,
                )

        records = list(question_records.values())
        for record in records:
            costs = cost_cache[record.question_id]
            if not costs:
                continue

            max_cost = max(value for _, value in costs)
            if max_cost <= 0:
                normalised_costs = {method_idx: 0.0 for method_idx, _ in costs}
            else:
                normalised_costs = {
                    method_idx: math.sqrt(cost) / math.sqrt(max_cost)
                    for method_idx, cost in costs
                }

            for method_idx, stats in record.method_stats.items():
                stats.cost = normalised_costs.get(method_idx, 0.0)
                stats.utility = 0.0

        records.sort(key=lambda r: r.question_id)
        return RouterDataset(questions=records, methods=reasoning_methods)
