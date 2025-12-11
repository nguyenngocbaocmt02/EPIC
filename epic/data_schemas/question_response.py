from __future__ import annotations

from pathlib import Path
import json
import random
from typing import Any, Iterator
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

class RawOutput(BaseModel):
    """Represents a single raw model output."""

    model_config = ConfigDict(extra="ignore")

    path_idx: int
    text: str
    value: list[float] = Field(default_factory=list)
    completion_tokens: int


class RawItem(BaseModel):
    """Represents a raw question item."""

    model_config = ConfigDict(extra="ignore")

    question: str
    groundtruth: str
    output: list[RawOutput] = Field(default_factory=list)


class EnrichedOutput(BaseModel):
    """Represents an enriched output entry."""

    model_config = ConfigDict(extra="forbid")

    path_idx: int
    text: str
    value: list[float]
    completion_tokens: int
    final_answer: str
    is_correct: bool

    @classmethod
    def from_raw(cls, raw: RawOutput, final_answer: str, is_correct: bool) -> EnrichedOutput:
        return cls(
            path_idx=raw.path_idx,
            text=raw.text,
            value=raw.value,
            completion_tokens=raw.completion_tokens,
            final_answer=final_answer,
            is_correct=is_correct,
        )


class EnrichedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    groundtruth: str
    groundtruth_answer: str
    output: list[EnrichedOutput]

    @classmethod
    def from_raw(
        cls, raw: RawItem, groundtruth_answer: str, enriched_outputs: list[EnrichedOutput]
    ) -> EnrichedItem:
        return cls(
            question=raw.question,
            groundtruth=raw.groundtruth,
            groundtruth_answer=groundtruth_answer,
            output=enriched_outputs,
        )

    @classmethod
    def from_jsonl_file(cls, path: Path) -> list[EnrichedItem]:
        return [item for item in cls.iter_jsonl_items(path)]

    @classmethod
    def from_jsonl_file_with_index(cls, path: Path, idx: int) -> EnrichedItem:
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i == idx:
                    return cls(**json.loads(line))
        raise IndexError(f"Index {idx} out of range for file: {path}")

    @classmethod
    def iter_jsonl_items(cls, path: Path) -> Iterator[EnrichedItem]:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield cls(**json.loads(line))

    @staticmethod
    def count_jsonl_items(path: Path) -> int:
        """Return the number of non-empty JSONL lines in the file."""
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def limit_outputs(
        self, number_of_outputs: int, uncertain: bool = False, weights: list[float] | None = None
    ) -> EnrichedItem:
        if uncertain and len(self.output) > number_of_outputs:
            if weights and len(weights) == len(self.output):
                selected = random.choices(self.output, weights=weights, k=number_of_outputs)
            else:
                selected = random.sample(self.output, number_of_outputs)
        else:
            selected = self.output[: min(number_of_outputs, len(self.output))]

        return EnrichedItem(
            question=self.question,
            groundtruth=self.groundtruth,
            groundtruth_answer=self.groundtruth_answer,
            output=selected,
        )

    @property
    def token_usage(self):
        tokens = [output.completion_tokens for output in self.output]
        if not tokens:
            return 0.0
        return float(np.sum(tokens))