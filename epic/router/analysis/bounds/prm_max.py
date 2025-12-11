from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Callable

from .math_utils import clip_probability, ensure_positive, phi, validate_probability_vector

@dataclass(frozen=True)
class PRMMaxParams:
    probabilities: Sequence[float]
    means: Sequence[float]
    stds: Sequence[float]
    num_samples: int

class PRMMaxBound:
    @staticmethod
    def build_params(
        probabilities: Sequence[float],
        means: Sequence[float],
        stds: Sequence[float],
        *,
        num_samples: int,
    ) -> PRMMaxParams:
        return PRMMaxParams(
            probabilities=probabilities,
            means=means,
            stds=stds,
            num_samples=num_samples,
        )

    @staticmethod
    def _infimum_bound(
        N: float,
        p1: float,
        mu1: float,
        sigma1: float,
        pk: float,
        muk: float,
        sigmak: float,
        phi: Callable[[float], float],
        t_min: float = -200,
        t_max: float = 200,
        num_points: int = 10000,
    ) -> float:
        best = float('inf')
        for i in range(num_points + 1):
            t = t_min + (t_max - t_min) * i / num_points
            phi1 = phi((t - mu1) / sigma1)
            phi_k = phi((t - muk) / sigmak)
            base1 = clip_probability(1.0 - p1 * (1.0 - phi1))
            basek = clip_probability(1.0 - pk * (1.0 - phi_k))
            term1 = math.pow(base1, N)
            term2 = 1.0 - math.pow(basek, N)
            value = term1 + term2
            if value < best:
                best = value
        return best

    @staticmethod
    def lower(params: PRMMaxParams) -> float:
        p1 = params.probabilities[0]
        mu1 = params.means[0]
        sigma1 = ensure_positive(params.stds[0])
        N = params.num_samples

        total_penalty = 0.0
        for pk, muk, sigmak in zip(
            params.probabilities[1:], params.means[1:], params.stds[1:]
        ):
            sigmak = ensure_positive(sigmak)
            if sigma1 <= sigmak:
                continue
            infimum = PRMMaxBound._infimum_bound(
                N, p1, mu1, sigma1, pk, muk, sigmak, phi
            )
            total_penalty += infimum
        return clip_probability(1.0 - total_penalty)

    @staticmethod
    def upper(params: PRMMaxParams) -> float:
        p1 = params.probabilities[0]
        mu1 = params.means[0]
        sigma1 = ensure_positive(params.stds[0])
        N = params.num_samples

        penalties: list[float] = []
        for pk, muk, sigmak in zip(
            params.probabilities[1:], params.means[1:], params.stds[1:]
        ):
            sigmak = ensure_positive(sigmak)
            if sigmak <= sigma1:
                continue
            infimum = PRMMaxBound._infimum_bound(
                N, p1, mu1, sigma1, pk, muk, sigmak, phi
            )
            penalties.append(infimum)
        if not penalties:
            return 1.0
        return clip_probability(min(penalties))

    @staticmethod
    def branch(params: PRMMaxParams) -> str:
        sigma1 = ensure_positive(params.stds[0])

        lowers = all(
            sigma1 > ensure_positive(sigma_k)
            for sigma_k in params.stds[1:]
        )
        uppers = any(
            ensure_positive(sigma_k) > sigma1
            for sigma_k in params.stds[1:]
        )
        if lowers:
            return "lower"
        if uppers:
            return "upper"
        return "equal"

    @staticmethod
    def equal(params: PRMMaxParams) -> float:
        sigma1 = ensure_positive(params.stds[0])

        tie_indices = [
            idx
            for idx, sigma in enumerate(params.stds)
            if ensure_positive(sigma) == sigma1
        ]

        tie_indices.sort()
        group_probability = sum(params.probabilities[idx] for idx in tie_indices)

        weights = [
            params.probabilities[idx] / group_probability for idx in tie_indices
        ]
        grouped_mean = sum(
            weight * params.means[idx] for weight, idx in zip(weights, tie_indices)
        )
        grouped_variance = sum(
            weight
            * (
                ensure_positive(params.stds[idx]) ** 2
                + (params.means[idx] - grouped_mean) ** 2
            )
            for weight, idx in zip(weights, tie_indices)
        )
        grouped_std = math.sqrt(max(grouped_variance, 0.0))

        remaining_indices = [
            idx for idx in range(len(params.probabilities)) if idx not in tie_indices
        ]
        grouped_probabilities = [group_probability] + [
            params.probabilities[idx] for idx in remaining_indices
        ]
        grouped_means = [grouped_mean] + [
            params.means[idx] for idx in remaining_indices
        ]
        grouped_stds = [grouped_std] + [
            params.stds[idx] for idx in remaining_indices
        ]

        grouped_params = PRMMaxBound.build_params(
            probabilities=grouped_probabilities,
            means=grouped_means,
            stds=grouped_stds,
            num_samples=params.num_samples,
        )

        bound = PRMMaxBound.lower(grouped_params)

        share = params.probabilities[0] / group_probability
        return clip_probability(bound * share)
