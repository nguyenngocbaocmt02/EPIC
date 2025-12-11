from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class AnswerStatistics:
    probabilities: List[float]
    means: List[float]
    stds: List[float]

    @classmethod
    def empty(cls) -> AnswerStatistics:
        return cls(probabilities=[], means=[], stds=[])


@dataclass(frozen=True)
class BranchDecision:
    branch: str


@dataclass(frozen=True)
class BoundCurveResult:
    branch: str
    values: List[float]


@dataclass(frozen=True)
class ProbabilityEstimate:
    value: Optional[float]
