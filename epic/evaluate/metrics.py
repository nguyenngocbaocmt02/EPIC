from __future__ import annotations

from pydantic import BaseModel, Field

class Metrics(BaseModel):
    total: int
    correct: int
    accuracy: float
    token_usage_total: float = 0.0
    token_usage_per_question: float = 0.0
    bound_met: int = 0
    bound_rate: float = 0.0
    meta_data: dict[str, float] = Field(default_factory=dict)
