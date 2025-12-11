from __future__ import annotations

import math
from typing import Sequence


def clip_probability(value: float) -> float:
    return max(0.0, min(1.0, value))


def ensure_positive(value: float, eps: float = 1e-9) -> float:
    return value if value > eps else eps


def phi(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def validate_probability_vector(
    probabilities: Sequence[float],
    *,
    tol: float = 1e-6,
) -> None:

    total = sum(probabilities)
    if not math.isclose(total, 1.0, rel_tol=tol, abs_tol=tol):
        raise ValueError("Probabilities must sum to one.")

    for p in probabilities:
        if p < 0.0:
            raise ValueError("Probabilities must be non-negative.")
