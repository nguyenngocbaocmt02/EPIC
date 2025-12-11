from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

from epic.data_schemas.aggregators import AggregatorTypes
from epic.data_schemas.question_response import EnrichedOutput

from .bounds import MajorityBound, MajorityVoteParams, PRMMaxBound, PRMMaxParams, PRMSumBound, PRMSumParams
from .results import AnswerStatistics

Reducer = Callable[[EnrichedOutput], float | None]


@dataclass(frozen=True)
class BoundConfig:
    build_params: Callable[[AnswerStatistics, int], object]
    lower: Callable[[object], float | None]
    upper: Callable[[object], float | None]
    equal: Callable[[object], float | None]
    branch: Callable[[object], str]
    reducer: Reducer


def _majority_reducer(_: EnrichedOutput) -> float:
    return 1.0


def _prm_min_reducer(output: EnrichedOutput) -> float | None:
    return min(output.value) if output.value else None


def _prm_last_reducer(output: EnrichedOutput) -> float | None:
    return output.value[-1] if output.value else None


def _build_majority(stats: AnswerStatistics, n: int = 1) -> MajorityVoteParams:
    return MajorityBound.build_params(stats.probabilities, num_samples=n)


def _build_prm_sum(stats: AnswerStatistics, n: int = 1) -> PRMSumParams:
    return PRMSumBound.build_params(stats.probabilities, stats.means, stats.stds, num_samples=n)


def _build_prm_max(stats: AnswerStatistics, n: int = 1) -> PRMMaxParams:
    return PRMMaxBound.build_params(stats.probabilities, stats.means, stats.stds, num_samples=n)


BOUND_CONFIGS: Dict[AggregatorTypes, BoundConfig] = {
    AggregatorTypes.MAJORITY_VOTE: BoundConfig(
        build_params=_build_majority,
        lower=MajorityBound.lower,
        upper=MajorityBound.upper,
        equal=MajorityBound.equal,
        branch=MajorityBound.branch,
        reducer=_majority_reducer,
    ),
    AggregatorTypes.PRM_MIN_VOTE: BoundConfig(
        build_params=_build_prm_sum,
        lower=PRMSumBound.lower,
        upper=PRMSumBound.upper,
        equal=PRMSumBound.equal,
        branch=PRMSumBound.branch,
        reducer=_prm_min_reducer,
    ),
    AggregatorTypes.PRM_LAST_VOTE: BoundConfig(
        build_params=_build_prm_sum,
        lower=PRMSumBound.lower,
        upper=PRMSumBound.upper,
        equal=PRMSumBound.equal,
        branch=PRMSumBound.branch,
        reducer=_prm_last_reducer,
    ),
    AggregatorTypes.PRM_MIN_MAX: BoundConfig(
        build_params=_build_prm_max,
        lower=PRMMaxBound.lower,
        upper=PRMMaxBound.upper,
        equal=PRMMaxBound.equal,
        branch=PRMMaxBound.branch,
        reducer=_prm_min_reducer,
    ),
    AggregatorTypes.PRM_LAST_MAX: BoundConfig(
        build_params=_build_prm_max,
        lower=PRMMaxBound.lower,
        upper=PRMMaxBound.upper,
        equal=PRMMaxBound.equal,
        branch=PRMMaxBound.branch,
        reducer=_prm_last_reducer,
    ),
}
