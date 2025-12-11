from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from epic.data_schemas.aggregators import (
    AggregatorTypes,
    BaseAggregator,
    AggregatorConfig,
    get_aggregator,
)
from epic.data_schemas.question_response import EnrichedItem
from epic.evaluate.metrics import Metrics


def resolve_record_path(config_path: Path) -> Path:
    for candidate in ("record_enriched.jsonl", "record.jsonl"):
        record_path = config_path.with_name(candidate)
        if record_path.exists():
            return record_path
    raise FileNotFoundError(
        f"Could not locate record_enriched.jsonl or record.jsonl near {config_path}"
    )


class ReasoningConfig(BaseModel):
    generation_distribution: dict[str, Any]
    aggregator_type: AggregatorTypes
    agg_config: dict[str, Any] = Field(default_factory=dict)
    effective_samples: int | None = None

    @classmethod
    def from_config_path(
        cls,
        config_path: Path,
        *,
        aggregator_type: AggregatorTypes,
        agg_config: dict[str, Any] | None = None,
        effective_samples: int | None = None,
    ) -> ReasoningConfig:
        with config_path.open("r", encoding="utf-8") as f:
            base_config = json.load(f)
        base_n = base_config.pop("N", None)
        if effective_samples is not None and base_n is not None and effective_samples > base_n:
            raise ValueError(
                "Cannot construct reasoning config with effective_samples larger than available samples"
            )
        return cls(
            generation_distribution=base_config,
            aggregator_type=aggregator_type,
            agg_config=agg_config or {},
            effective_samples=effective_samples or base_n,
        )

    def serialize(self, *, include_samples: bool = True) -> str:
        data = self.model_dump(mode="json")
        if not include_samples:
            data.pop("effective_samples", None)
        return json.dumps(data, sort_keys=True)

    @classmethod
    def deserialize(cls, serialized: str) -> ReasoningConfig:
        return cls.model_validate_json(serialized)

    @property
    def key(self) -> str:
        return self.serialize(include_samples=True)

    @property
    def family_key(self) -> str:
        return self.serialize(include_samples=False)


class ReasoningMethod:

    def __init__(self, reasoning_config: ReasoningConfig, record_path: Path):
        self.reasoning_config = reasoning_config
        self.record_path = record_path

        self.generation_distribution = reasoning_config.generation_distribution
        self.aggregator_type = reasoning_config.aggregator_type
        self.agg_config = reasoning_config.agg_config
        agg_config = AggregatorConfig(
            aggregator_type=self.aggregator_type,
            params=self.agg_config,
        )
        self.agg: BaseAggregator = get_aggregator(agg_config)
        self.N = reasoning_config.effective_samples
        self.method = self.generation_distribution.get("method", "unknown")
        
    @property
    def method_key(self) -> str:
        return self.reasoning_config.key

    @property
    def family_key(self) -> str:
        return self.reasoning_config.family_key

    @classmethod
    def from_config_path(
        cls,
        config_path: Path,
        *,
        aggregator_type: AggregatorTypes,
        agg_config: dict[str, Any] | None = None,
        effective_samples: int | None = None,
        record_path: Path | None = None,
    ) -> ReasoningMethod:
        reasoning_config = ReasoningConfig.from_config_path(
            config_path=config_path,
            aggregator_type=aggregator_type,
            agg_config=agg_config or {},
            effective_samples=effective_samples,
        )
        resolved_record_path = record_path if record_path is not None else resolve_record_path(config_path)
        return cls(reasoning_config, resolved_record_path)

    def evaluate(self) -> Metrics:
        total = 0
        correct = 0
        bound_met = 0
        token_usage_total = 0.0

        for item in EnrichedItem.iter_jsonl_items(self.record_path):
            total += 1
            limited_item = item.limit_outputs(self.N) if self.N else item
            result = self.agg.aggregate(limited_item)
            token_usage_total += limited_item.token_usage
            if result.selected_output.is_correct:
                correct += 1
            if getattr(result, "bound_condition_met", False):
                bound_met += 1

        token_usage_per_question = token_usage_total / total if total > 0 else 0.0

        return Metrics(
            total=total,
            correct=correct,
            accuracy=correct / total if total > 0 else 0.0,
            token_usage_total=token_usage_total,
            token_usage_per_question=token_usage_per_question,
            bound_met=bound_met,
            bound_rate=bound_met / total if total > 0 else 0.0,
        )

    def iter_evaluate(self):
        for item in EnrichedItem.iter_jsonl_items(self.record_path):
            limited_item = item.limit_outputs(self.N) if self.N else item
            result = self.agg.aggregate(limited_item)
            yield item, limited_item, result


class PoolOfReasoningMethod:
    def __init__(
        self,
        root_dir: Path | str | None = None,
        *,
        methods: list[ReasoningMethod] | None = None,
    ):
        if root_dir is None and methods is None:
            raise ValueError("PoolOfReasoningMethod requires a root_dir or a methods list.")
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.methods: list[ReasoningMethod] = list(methods) if methods is not None else []
        if methods is None:
            self._discover_methods()

    def _discover_methods(self) -> None:
        config_files = sorted(self.root_dir.glob("*/config_enriched.json"))
        for config_path in config_files:
            self._add_methods_from_config(config_path)

    def _add_methods_from_config(self, config_path: Path) -> None:
        with config_path.open("r", encoding="utf-8") as f:
            config_data = json.load(f)

        method = config_data.get("method", "unknown")
        n_value = config_data.get("N")
        if n_value is None:
            raise ValueError(f"Config {config_path} is missing the 'N' field.")
        aggregators = self._get_aggregators_for_method(method)
        n_values = self._get_n_values_for_method(method, n_value)
        record_path = resolve_record_path(config_path)

        for agg_type in aggregators:
            for n in n_values:
                effective_samples = n if method == "best_of_n" else None
                reasoning_config = ReasoningConfig.from_config_path(
                    config_path=config_path,
                    aggregator_type=agg_type,
                    agg_config={},
                    effective_samples=effective_samples,
                )
                method_instance = ReasoningMethod(reasoning_config, record_path)
                self.methods.append(method_instance)

    def _get_aggregators_for_method(self, method: str) -> list[AggregatorTypes]:
        standard = [
            AggregatorTypes.MAJORITY_VOTE,
            AggregatorTypes.PRM_MIN_MAX,
            AggregatorTypes.PRM_MIN_VOTE,
            AggregatorTypes.PRM_LAST_MAX,
            AggregatorTypes.PRM_LAST_VOTE,
        ]
        if method == "cot":
            return [AggregatorTypes.MAJORITY_VOTE]
        return standard

    def _get_n_values_for_method(self, method: str, config_n: int) -> list[int]:
        if method == "best_of_n":
            candidates = [n for n in [1, 2, 4, 8, 16] if n <= config_n]
            if not candidates:
                candidates = [config_n]
            return candidates
        return [config_n]

    def evaluate_all(self) -> list[tuple[ReasoningMethod, Metrics]]:
        results: list[tuple[ReasoningMethod, Metrics]] = []
        total = len(self.methods)

        print(f"Evaluating {total} reasoning method configurations...\n")

        for idx, method in enumerate(self.methods, 1):
            method_desc = f"{method.method}_N{method.N}_{method.aggregator_type.value}"
            print(f"[{idx}/{total}] {method_desc}...", end=" ", flush=True)
            metrics = method.evaluate()
            results.append((method, metrics))
            print(f"Accuracy: {metrics.accuracy:.4f}")

        return results

    def __len__(self) -> int:
        return len(self.methods)

    def __iter__(self):
        return iter(self.methods)

    def __getitem__(self, index: int) -> ReasoningMethod:
        return self.methods[index]
