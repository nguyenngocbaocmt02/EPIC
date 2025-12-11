from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .math_utils import clip_probability, validate_probability_vector


@dataclass(frozen=True)
class MajorityVoteParams:
    probabilities: Sequence[float]
    num_samples: int

class MajorityBound:

    @staticmethod
    def build_params(probabilities: Sequence[float], *, num_samples: int) -> MajorityVoteParams:
        return MajorityVoteParams(probabilities=probabilities, num_samples=num_samples)

    @staticmethod
    def lower(params: MajorityVoteParams) -> float:
        """Lower bound on the probability of selecting the correct answer."""
        p1 = params.probabilities[0]
        penalties = [
             math.exp(-params.num_samples * (math.sqrt(p1) - math.sqrt(pk)) ** 2)
            for pk in params.probabilities[1:]
        ]
        return clip_probability(1.0 - sum(penalties))

    @staticmethod
    def upper(params: MajorityVoteParams) -> float:
        """
        Upper bound on the probability when an incorrect answer dominates.
        """
        p1 = params.probabilities[0]
        competitors = [pk for pk in params.probabilities[1:] if pk > p1]
        exponent = min(
            params.num_samples * (math.sqrt(pk) - math.sqrt(p1)) ** 2 for pk in competitors
        )
        return clip_probability( math.exp(-exponent))

    @staticmethod 
    def equal(params: MajorityVoteParams) -> float:
        """
        Equal probability when there is a tie.
        """
        p1 = params.probabilities[0]
        competitors = [pk for pk in params.probabilities[1:] if pk == p1]
        group_top_probs = [p1 * (1 + len(competitors))] + [pk for pk in params.probabilities[1:] if pk != p1]
        bound = MajorityBound.lower(
            MajorityVoteParams(probabilities=group_top_probs, num_samples=params.num_samples)
        )
        return clip_probability(bound / (1 + len(competitors)))
    
    @staticmethod
    def branch(params: MajorityVoteParams) -> str:
        p1 = params.probabilities[0]
        if all(p1 > pk for pk in params.probabilities[1:]):
            return "lower"
        if any(p1 < pk for pk in params.probabilities[1:]):
            return "upper"
        return "equal"
