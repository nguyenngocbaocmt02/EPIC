from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from epic.evaluate.metrics import Metrics
from epic.data_schemas.reasoning import ReasoningConfig


def method_label(config: ReasoningConfig) -> str:
    method_name = config.generation_distribution.get("method", "unknown")
    agg = config.aggregator_type.value
    samples = config.effective_samples if config.effective_samples is not None else "-"
    return f"{method_name}-{agg}-N{samples}"


class Report(BaseModel):
    reasoning_config: ReasoningConfig
    metrics: Metrics


class RouterSummary(BaseModel):
    accuracy: float
    correct: int
    total: int
    token_usage_total: float = 0.0
    token_usage_per_question: float = 0.0


class RouterCallFrequency(BaseModel):
    label: str
    count: int


class FullReport(BaseModel):
    timestamp: str
    reports: list[Report]
    router_summary: RouterSummary | None = None
    router_call_frequencies: list[RouterCallFrequency] = Field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "# Evaluation Report\n",
            f"**Time:** {self.timestamp}",
            "\n",
            "| Method | Accuracy | Correct/Total | Bound Met | Bound Rate | Metadata | Config |",
            "|--------|----------|---------------|-----------|------------|----------|--------|",
        ]
        for report in self.reports:
            metrics = report.metrics
            config_dump = report.reasoning_config.model_dump(mode="json")
            lines.append(
                f"| {method_label(report.reasoning_config)} | {metrics.accuracy:.4f} | "
                f"{metrics.correct}/{metrics.total} | {metrics.bound_met} | {metrics.bound_rate:.4f} | "
                f"`{json.dumps(metrics.meta_data)}` | `{json.dumps(config_dump)[0:50]}` |"
            )
        if self.router_summary is not None:
            summary = self.router_summary
            lines.extend(
                [
                    "\n## Router Summary",
                    f"- Accuracy: {summary.accuracy:.4f} ({summary.correct}/{summary.total})",
                    f"- Questions evaluated: {summary.total}",
                    f"- Token usage (total): {summary.token_usage_total:.0f}",
                    f"- Token usage (per question): {summary.token_usage_per_question:.2f}",
                ]
            )
        if self.router_call_frequencies:
            lines.append("\n### Router Method Call Frequency")
            for freq in self.router_call_frequencies:
                lines.append(f"- {freq.label}: {freq.count}")
        return "\n".join(lines)
