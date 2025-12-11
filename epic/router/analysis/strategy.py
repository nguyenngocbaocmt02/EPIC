from __future__ import annotations

import math
from collections import defaultdict
from typing import List, Optional, Sequence

import numpy as np

from epic.data_schemas.aggregators import AggregatorTypes
from epic.data_schemas.question_response import EnrichedItem

from .config import BOUND_CONFIGS, BoundConfig
from .results import (
    AnswerStatistics,
    BoundCurveResult,
    BranchDecision,
    ProbabilityEstimate,
)


class AggregatorProbabilityStrategy:
    def __init__(self, aggregator: AggregatorTypes):
        self.aggregator = aggregator

    def _get_config(self) -> Optional[BoundConfig]:
        return BOUND_CONFIGS.get(self.aggregator)

    def compute_statistics(self, enriched_item: EnrichedItem) -> AnswerStatistics:
        config = self._get_config()
        if not config:
            return AnswerStatistics.empty()

        reducer = config.reducer
        correct_scores: List[float] = []
        incorrect_scores: defaultdict[str, List[float]] = defaultdict(list)

        for output in enriched_item.output:
            score = reducer(output)
            if score is None:
                continue
            if output.is_correct:
                correct_scores.append(score)
            else:
                incorrect_scores[output.final_answer].append(score)

        total = len(correct_scores) + sum(len(scores) for scores in incorrect_scores.values())
        if total == 0:
            return AnswerStatistics.empty()

        probabilities: List[float] = []
        means: List[float] = []
        stds: List[float] = []

        probabilities.append(len(correct_scores) / total)
        if correct_scores:
            means.append(float(np.mean(correct_scores)))
            variance = float(np.var(correct_scores, ddof=1)) if len(correct_scores) > 1 else 1e-6
            stds.append(math.sqrt(max(variance, 1e-6)))
        else:
            means.append(0.0)
            stds.append(math.sqrt(1e-6))

        for final_answer in sorted(incorrect_scores.keys()):
            scores = incorrect_scores[final_answer]
            probabilities.append(len(scores) / total)
            means.append(float(np.mean(scores)) if scores else 0.0)
            variance = float(np.var(scores, ddof=1)) if len(scores) > 1 else 1e-6
            stds.append(math.sqrt(max(variance, 1e-6)))

        return AnswerStatistics(probabilities=probabilities, means=means, stds=stds)

    def determine_branch(self, stats: AnswerStatistics) -> BranchDecision:
        if len(stats.probabilities) < 2:
            return BranchDecision("lower")
        config = self._get_config()
        params = config.build_params(stats)
        return BranchDecision(config.branch(params))

    def bound_curve(self, stats: AnswerStatistics, ns: Sequence[int]) -> BoundCurveResult:
        decision = self.determine_branch(stats)
        branch = decision.branch

        if len(stats.probabilities) < 2:
            value = 1.0
            return BoundCurveResult(branch=branch, values=[value for _ in ns])

        config = self._get_config()
        values: List[float] = []
        for n in ns:
            params = config.build_params(stats, n)
            if branch == "lower":
                bound = config.lower(params)
            elif branch == "upper":
                bound = config.upper(params)
            elif branch == "equal":
                bound = config.equal(params)
            else:
                raise ValueError(f"Unknown branch type: {branch}")
            values.append(bound)

        return BoundCurveResult(branch=branch, values=values)

    def estimate_probability(self, stats: AnswerStatistics, n_samples: int) -> ProbabilityEstimate:
        if len(stats.probabilities) < 2:
            return ProbabilityEstimate(1.0)

        decision = self.determine_branch(stats)
        config = self._get_config()
        if not config:
            return ProbabilityEstimate(None)

        params = config.build_params(stats, n_samples)
        if decision.branch == "upper":
            upper = config.upper(params)
            return ProbabilityEstimate(upper if upper is not None else 0.0)
        if decision.branch == "lower":
            lower = config.lower(params)
            return ProbabilityEstimate(lower if lower is not None else 0.0)
        if decision.branch == "equal":
            equal = config.equal(params)
            return ProbabilityEstimate(equal if equal is not None else 0.0)

        raise ValueError(f"Unknown branch type: {decision.branch}")
