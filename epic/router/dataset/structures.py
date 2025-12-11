from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from epic.data_schemas.reasoning import PoolOfReasoningMethod, ReasoningConfig, ReasoningMethod


class MethodQuestionStats(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accuracy: float
    cost: float
    utility: float
    probability_target: float | None = None


class QuestionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: str
    prompt: str
    ground_truth: str
    method_stats: dict[int, MethodQuestionStats] = Field(default_factory=dict)
    best_method_index: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_method_stats(cls, values: dict) -> dict:
        stats = values.get("method_stats")
        if isinstance(stats, dict):
            coerced: dict[int, MethodQuestionStats] = {}
            for key, stat in stats.items():
                coerced[int(key)] = stat
            values["method_stats"] = coerced
        return values


class RouterDataset(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    questions: list[QuestionRecord]
    methods: PoolOfReasoningMethod

    @model_validator(mode="before")
    @classmethod
    def _coerce_methods(cls, values: dict) -> dict:
        methods = values.get("methods")
        if methods is None:
            raise ValueError("Serialized router dataset is missing 'methods'.")

        if isinstance(methods, PoolOfReasoningMethod):
            return values

        if not isinstance(methods, list):
            raise TypeError(f"Unsupported methods payload: {methods!r}")

        coerced: list[ReasoningMethod] = []
        for entry in methods:
            if not isinstance(entry, dict):
                raise TypeError(f"Invalid reasoning method entry: {entry!r}")

            config_payload = entry.get("config")
            record_path_value = entry.get("record_path")
            if config_payload is None or record_path_value is None:
                raise ValueError(f"Invalid reasoning method entry: {entry!r}")

            config = ReasoningConfig.deserialize(config_payload)
            record_path = Path(record_path_value)
            coerced.append(ReasoningMethod(config, record_path))

        values["methods"] = PoolOfReasoningMethod(methods=coerced)
        return values

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        return {
            "questions": [question.model_dump(mode="json") for question in self.questions],
            "methods": [
                {
                    "config": method.reasoning_config.serialize(include_samples=True),
                    "record_path": str(method.record_path),
                }
                for method in self.methods
            ],
        }

    @property
    def families(self) -> dict[str, list[int]]:
        families: dict[str, list[int]] = {}
        for idx, method in enumerate(self.methods):
            families.setdefault(method.family_key, []).append(idx)
        return families

    def utilities_matrix(self) -> np.ndarray:
        matrix = np.zeros((len(self.questions), len(self.methods)), dtype=np.float32)
        for q_idx, record in enumerate(self.questions):
            for method_idx, stats in record.method_stats.items():
                matrix[q_idx, method_idx] = stats.utility
        return matrix

    def accuracy_matrix(self) -> np.ndarray:
        matrix = np.zeros((len(self.questions), len(self.methods)), dtype=np.float32)
        for q_idx, record in enumerate(self.questions):
            for method_idx, stats in record.method_stats.items():
                matrix[q_idx, method_idx] = stats.accuracy
        return matrix

    def cost_matrix(self) -> np.ndarray:
        matrix = np.zeros((len(self.questions), len(self.methods)), dtype=np.float32)
        for q_idx, record in enumerate(self.questions):
            for method_idx, stats in record.method_stats.items():
                matrix[q_idx, method_idx] = stats.cost
        return matrix

    def probability_targets_matrix(self) -> np.ndarray:
        matrix = np.full((len(self.questions), len(self.methods)), np.nan, dtype=np.float32)
        for q_idx, record in enumerate(self.questions):
            for method_idx, stats in record.method_stats.items():
                if stats.probability_target is not None:
                    matrix[q_idx, method_idx] = stats.probability_target
        return matrix

    def apply_tradeoff(self, lambda_tradeoff: float, threshold: float = 0.05) -> None:
        accuracy_totals: dict[int, float] = {}
        accuracy_counts: dict[int, int] = {}
        for record in self.questions:
            for method_idx, stats in record.method_stats.items():
                accuracy_totals[method_idx] = accuracy_totals.get(method_idx, 0.0) + stats.accuracy
                accuracy_counts[method_idx] = accuracy_counts.get(method_idx, 0) + 1

        average_accuracy: dict[int, float] = {
            method_idx: accuracy_totals[method_idx] / accuracy_counts[method_idx]
            for method_idx in accuracy_totals
            if accuracy_counts[method_idx] > 0
        }
        for record in self.questions:
            if not record.method_stats:
                record.best_method_index = None
                continue

            filtered_methods = {
                method_idx: stats
                for method_idx, stats in record.method_stats.items()
                if stats.accuracy >= 0.7
            }

            use_methods = filtered_methods if filtered_methods else {
                method_idx: stats
                for method_idx, stats in record.method_stats.items()
            }
            if not use_methods:
                use_methods = record.method_stats
                
            utilities: dict[int, float] = {}
            best_utility = -float("inf")
            best_method_idx = None

            acc_values = [stats.accuracy for stats in use_methods.values()]
            acc_mean = sum(acc_values) / len(acc_values)

            acc_var = sum((a - acc_mean) ** 2 for a in acc_values) / len(acc_values)
            acc_std = acc_var ** 0.5
            for method_idx, stats in use_methods.items():
                if acc_std > 1e-8:
                    acc_norm = (stats.accuracy - acc_mean) / acc_std
                else:
                    acc_norm = 0.0
      
                utility = (
                    lambda_tradeoff * acc_norm
                    + (1.0 - lambda_tradeoff) * (1 - stats.cost)
                )

                stats.utility = utility
                utilities[method_idx] = utility

                if utility > best_utility:
                    best_utility = utility
                    best_method_idx = method_idx
  
            best_cost = use_methods[best_method_idx].cost
            best_accuracty = use_methods[best_method_idx].accuracy
            best_methods = [
                method_idx
                for method_idx, stats in use_methods.items()
                if (abs(stats.accuracy - best_accuracty) <= threshold)
                and (abs(stats.cost - best_cost) <= threshold)
            ]

            if best_methods:
                record.best_method_index = max(
                    best_methods,
                    key=lambda idx: (
                        average_accuracy.get(idx, float("-inf")),
                        -idx
                    )
                )
            else:
                record.best_method_index = None
