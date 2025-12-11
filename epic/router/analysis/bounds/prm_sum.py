from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .math_utils import clip_probability, validate_probability_vector

@dataclass(frozen=True)
class PRMSumParams:
    probabilities: Sequence[float]
    means: Sequence[float]
    stds: Sequence[float]
    num_samples: int

def _exp_term(mu: float, sigma: float, t: float, negate: bool) -> float:
    adjusted_mu = -mu if negate else mu
    return math.exp(adjusted_mu * t + 0.5 * (sigma**2) * (t**2))


def _objective(
    n: int,
    p1: float,
    pk: float,
    mu1: float,
    muk: float,
    sigma1: float,
    sigmak: float,
    t: float,
) -> float:
    term_pos = _exp_term(mu1, sigma1, t, negate=True)
    term_neg = _exp_term(muk, sigmak, t, negate=False)
    return n * p1 * (term_pos - 1.0) + n * pk * (term_neg - 1.0)


def _gradient(
    n: int,
    p1: float,
    pk: float,
    mu1: float,
    muk: float,
    sigma1: float,
    sigmak: float,
    t: float,
) -> float:
    term_pos = _exp_term(mu1, sigma1, t, negate=True)
    term_neg = _exp_term(muk, sigmak, t, negate=False)
    a_pos = -mu1 + (sigma1**2) * t
    a_neg = muk + (sigmak**2) * t
    return n * p1 * term_pos * a_pos + n * pk * term_neg * a_neg


def _hessian(
    n: int,
    p1: float,
    pk: float,
    mu1: float,
    muk: float,
    sigma1: float,
    sigmak: float,
    t: float,
) -> float:
    term_pos = _exp_term(mu1, sigma1, t, negate=True)
    term_neg = _exp_term(muk, sigmak, t, negate=False)
    a_pos = -mu1 + (sigma1**2) * t
    a_neg = muk + (sigmak**2) * t
    b_pos = sigma1**2
    b_neg = sigmak**2
    return n * p1 * term_pos * (a_pos**2 + b_pos) + n * pk * term_neg * (a_neg**2 + b_neg)


def _newton_minimiser(
    objective,
    gradient,
    hessian,
    *,
    initial: float = 1e-2,
    tol: float = 1e-6,
    max_iter: int = 50,
) -> float:
    t = max(initial, 1e-6)
    for _ in range(max_iter):
        grad = gradient(t)
        if abs(grad) < tol:
            break
        hess = hessian(t)
        if hess <= 0.0:
            break
        step = grad / hess
        t_new = t - step
        if t_new <= 0.0:
            t_new = t / 2.0
        if abs(t_new - t) < tol * max(1.0, t):
            t = t_new
            break
        t = t_new
    return max(t, 1e-6)


def _grid_search_minimiser(
    objective, *, lower: float = 1e-6, upper: float = 10.0, steps: int = 200
) -> float:
    best_t = lower
    best_value = objective(lower)
    for i in range(1, steps + 1):
        t = lower + (upper - lower) * i / steps
        value = objective(t)
        if value < best_value:
            best_value = value
            best_t = t
    return best_t


def _solve_convex_problem(objective, gradient, hessian) -> float:
    t_newton = _newton_minimiser(objective, gradient, hessian)
    candidate_ts = [
        t_newton,
        _grid_search_minimiser(objective, lower=1e-6, upper=5.0),
        _grid_search_minimiser(objective, lower=5.0, upper=15.0),
    ]
    values = [objective(t) for t in candidate_ts]
    return min(values)


class PRMSumBound:
    """Computation helpers for PRM sum-style probability bounds."""

    @staticmethod
    def build_params(
        probabilities: Sequence[float],
        means: Sequence[float],
        stds: Sequence[float],
        *,
        num_samples: int,
    ) -> PRMSumParams:
        return PRMSumParams(
            probabilities=probabilities,
            means=means,
            stds=stds,
            num_samples=num_samples,
        )

    @staticmethod
    def lower(params: PRMSumParams) -> float:
        p1 = params.probabilities[0]
        mu1 = params.means[0]
        sigma1 = params.stds[0]

        penalties: list[float] = []
        for pk, muk, sigmak in zip(
            params.probabilities[1:], params.means[1:], params.stds[1:]
        ):
            if p1 * mu1 <= pk * muk:
                continue

            def objective(t: float) -> float:
                return _objective(params.num_samples, p1, pk, mu1, muk, sigma1, sigmak, t)

            def gradient(t: float) -> float:
                return _gradient(params.num_samples, p1, pk, mu1, muk, sigma1, sigmak, t)

            def hessian(t: float) -> float:
                return _hessian(params.num_samples, p1, pk, mu1, muk, sigma1, sigmak, t)

            min_value = _solve_convex_problem(objective, gradient, hessian)
            penalties.append(math.exp(min_value))

        return clip_probability(1.0 - sum(penalties))

    @staticmethod
    def upper(params: PRMSumParams) -> float:
        p1 = params.probabilities[0]
        mu1 = params.means[0]
        sigma1 = params.stds[0]

        worst_case: list[float] = []
        for pk, muk, sigmak in zip(
            params.probabilities[1:], params.means[1:], params.stds[1:]
        ):
            if p1 * mu1 >= pk * muk:
                continue

            def objective(t: float) -> float:
                return _objective(params.num_samples, pk, p1, muk, mu1, sigmak, sigma1, t)

            def gradient(t: float) -> float:
                return _gradient(params.num_samples, pk, p1, muk, mu1, sigmak, sigma1, t)

            def hessian(t: float) -> float:
                return _hessian(params.num_samples, pk, p1, muk, mu1, sigmak, sigma1, t)

            min_value = _solve_convex_problem(objective, gradient, hessian)
            worst_case.append(math.exp(min_value))

        return clip_probability(min(worst_case))

    @staticmethod
    def equal(params: PRMSumParams) -> float:
        reference = params.probabilities[0] * params.means[0]

        tie_indices = [
            idx
            for idx in range(len(params.probabilities))
            if params.probabilities[idx] * params.means[idx] == reference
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
            * (params.stds[idx] ** 2 + (params.means[idx] - grouped_mean) ** 2)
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

        grouped_params = PRMSumBound.build_params(
            probabilities=grouped_probabilities,
            means=grouped_means,
            stds=grouped_stds,
            num_samples=params.num_samples,
        )
        bound = PRMSumBound.lower(grouped_params)

        share = params.probabilities[0] / group_probability
        return clip_probability(bound * share)

    @staticmethod
    def branch(params: PRMSumParams) -> str:
        p1 = params.probabilities[0]
        mu1 = params.means[0]
        reference = p1 * mu1
        products = [
            pk * muk for pk, muk in zip(params.probabilities[1:], params.means[1:])
        ]
        lowers = all(
            reference > value
            for value in products
        )
        uppers = any(
            reference < value
            for value in products
        )
        if lowers:
            return "lower"
        if uppers:
            return "upper"
        return "equal"
