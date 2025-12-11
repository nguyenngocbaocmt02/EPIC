from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field
import torch

from epic.data_schemas.question_response import EnrichedItem, EnrichedOutput

class AggregatorTypes(str, Enum):
    MAJORITY_VOTE = "majority_vote"
    PRM_MIN_MAX = "prm_min_max"
    PRM_MIN_VOTE = "prm_min_vote"
    PRM_LAST_MAX = "prm_last_max"
    PRM_LAST_VOTE = "prm_last_vote"
    GT_KNOWN_MAJORITY_VOTE = "gt_known_majority_vote"
    GT_KNOWN_PRM_MIN_MAX = "gt_known_prm_min_max"
    GT_KNOWN_PRM_MIN_VOTE = "gt_known_prm_min_vote"
    GT_KNOWN_PRM_LAST_MAX = "gt_known_prm_last_max"
    GT_KNOWN_PRM_LAST_VOTE = "gt_known_prm_last_vote"
    PARAMETERIZED_GT = "parameterized_gt"

STANDARD_AGGREGATORS: Sequence[AggregatorTypes] = (
    AggregatorTypes.MAJORITY_VOTE,
    AggregatorTypes.PRM_MIN_MAX,
    AggregatorTypes.PRM_LAST_MAX,
    AggregatorTypes.PRM_MIN_VOTE,
    AggregatorTypes.PRM_LAST_VOTE,
)

EFFECTIVE_AGGREGATORS: Sequence[AggregatorTypes] = (
    AggregatorTypes.MAJORITY_VOTE,
    AggregatorTypes.PRM_MIN_VOTE,
    AggregatorTypes.PRM_LAST_VOTE,
)

class AggregationResult(BaseModel):
    selected_output: EnrichedOutput
    bound_condition_met: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseAggregator(ABC):
    """Base class for all aggregators."""

    @abstractmethod
    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        raise NotImplementedError

    def _extract_answers(self, item: EnrichedItem) -> list[str]:
        return [output.final_answer for output in item.output]

    def _extract_scores(self, item: EnrichedItem) -> list[list[float]]:
        return [output.value for output in item.output]

    def _get_output_by_index(self, item: EnrichedItem, index: int) -> EnrichedOutput:
        return item.output[index]

    def _find_output_by_answer(self, item: EnrichedItem, answer: str) -> EnrichedOutput:
        for output in item.output:
            if output.final_answer == answer:
                return output
        raise ValueError(f"No output found with answer: {answer}")


class MajorityVoteAggregator(BaseAggregator):
    """Select the most frequent answer using exact string matching."""

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        answers = self._extract_answers(item)
        answer_counts = Counter(answers)
        most_common_answer = answer_counts.most_common(1)[0][0]

        selected_output = self._find_output_by_answer(item, most_common_answer)
        return AggregationResult(selected_output=selected_output)


class PRMMinMaxAggregator(BaseAggregator):
    """Select answer with highest minimum PRM score."""

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        max_min_score = float("-inf")
        selected_output = None

        for output in item.output:
            min_score = min(output.value) if output.value else -1.0
            if min_score > max_min_score:
                max_min_score = min_score
                selected_output = output

        if selected_output is None:
            selected_output = item.output[0]

        return AggregationResult(selected_output=selected_output)


class PRMLastMaxAggregator(BaseAggregator):
    """Select answer with highest last PRM score."""

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        max_last_score = float("-inf")
        selected_output = None

        for output in item.output:
            last_score = output.value[-1] if output.value else -1.0
            if last_score > max_last_score:
                max_last_score = last_score
                selected_output = output

        if selected_output is None:
            selected_output = item.output[0]

        return AggregationResult(selected_output=selected_output)


class PRMMinVoteAggregator(BaseAggregator):
    """Vote using minimum PRM scores (sum scores for identical answers)."""

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        answer_scores = defaultdict(float)
        answer_first_output: dict[str, EnrichedOutput] = {}

        for output in item.output:
            answer = output.final_answer
            min_score = min(output.value) if output.value else -1.0
            answer_scores[answer] += min_score
            if answer not in answer_first_output:
                answer_first_output[answer] = output

        best_answer = max(answer_scores, key=answer_scores.get)
        selected_output = answer_first_output[best_answer]

        return AggregationResult(selected_output=selected_output)


class PRMLastVoteAggregator(BaseAggregator):
    """Vote using last PRM scores (sum scores for identical answers)."""

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        answer_scores = defaultdict(float)
        answer_first_output: dict[str, EnrichedOutput] = {}

        for output in item.output:
            answer = output.final_answer
            last_score = output.value[-1] if output.value else -1.0
            answer_scores[answer] += last_score
            if answer not in answer_first_output:
                answer_first_output[answer] = output

        best_answer = max(answer_scores, key=answer_scores.get)
        selected_output = answer_first_output[best_answer]

        return AggregationResult(selected_output=selected_output)


class GTKnownMajorityVoteAggregator(BaseAggregator):
    """Ground-truth-aware majority vote selection."""

    def __init__(self):
        self.base_aggregator = MajorityVoteAggregator()

    def _check_majority_bound(self, item: EnrichedItem) -> bool:
        """Check if ground truth has majority over other answers."""
        answers = self._extract_answers(item)
        answer_counts = Counter(answers)
        most_common_answer = answer_counts.most_common(1)[0][0]
        most_common_output = self._find_output_by_answer(item, most_common_answer)
        return most_common_output.is_correct

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        bound_met = self._check_majority_bound(item)

        if bound_met:
            result = self.base_aggregator.aggregate(item)
            selected_output = result.selected_output
        else:
            selected_output = item.output[0]

        return AggregationResult(selected_output=selected_output, bound_condition_met=bound_met)


class GTKnownPRMMinMaxAggregator(BaseAggregator):
    """Ground-truth-aware PRM min-max selection."""

    def __init__(self):
        self.base_aggregator = PRMMinMaxAggregator()

    def _check_prm_min_max_bound(self, item: EnrichedItem) -> bool:
        """Check if the group with the highest std of min(value) corresponds to a correct answer."""
        groups = defaultdict(list)
        correctness_map: dict[str, bool] = {}

        for output in item.output:
            if not output.value:
                continue
            min_val = min(output.value)
            groups[output.final_answer].append(min_val)
            correctness_map[output.final_answer] = (
                correctness_map.get(output.final_answer, False) or output.is_correct
            )

        if not groups:
            return False
        std_map = {
            ans: np.std(min_values) if len(min_values) > 1 else 0.0 for ans, min_values in groups.items()
        }
        best_answer = max(std_map, key=std_map.get)
        return correctness_map.get(best_answer, False)

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        bound_met = self._check_prm_min_max_bound(item)

        if bound_met:
            result = self.base_aggregator.aggregate(item)
            selected_output = result.selected_output
        else:
            selected_output = item.output[0]

        return AggregationResult(selected_output=selected_output, bound_condition_met=bound_met)


class GTKnownPRMMinVoteAggregator(BaseAggregator):
    """Ground-truth-aware PRM min-vote selection."""

    def __init__(self):
        self.base_aggregator = PRMMinVoteAggregator()

    def _check_prm_min_vote_bound(self, item: EnrichedItem) -> bool:
        """Check if ground truth has highest summed min score."""
        answer_scores = defaultdict(float)
        answer_first_output: dict[str, EnrichedOutput] = {}

        for output in item.output:
            answer = output.final_answer
            min_score = min(output.value) if output.value else -1.0
            answer_scores[answer] += min_score
            if answer not in answer_first_output:
                answer_first_output[answer] = output

        best_answer = max(answer_scores, key=answer_scores.get)
        best_output = answer_first_output[best_answer]

        return best_output.is_correct

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        bound_met = self._check_prm_min_vote_bound(item)

        if bound_met:
            result = self.base_aggregator.aggregate(item)
            selected_output = result.selected_output
        else:
            selected_output = item.output[0]

        return AggregationResult(selected_output=selected_output, bound_condition_met=bound_met)


class GTKnownPRMLastMaxAggregator(BaseAggregator):
    """Ground-truth-aware PRM last-max selection."""

    def __init__(self):
        self.base_aggregator = PRMLastMaxAggregator()

    def _check_prm_last_max_bound(self, item: EnrichedItem) -> bool:
        """Check if the group with the highest std of last(value) corresponds to a correct answer."""
        groups = defaultdict(list)
        correctness_map: dict[str, bool] = {}

        for output in item.output:
            if not output.value:
                continue
            last_val = output.value[-1]
            groups[output.final_answer].append(last_val)
            correctness_map[output.final_answer] = (
                correctness_map.get(output.final_answer, False) or output.is_correct
            )

        if not groups:
            return False
        std_map = {
            ans: np.std(last_values) if len(last_values) > 1 else 0.0
            for ans, last_values in groups.items()
        }

        best_answer = max(std_map, key=std_map.get)
        return correctness_map.get(best_answer, False)

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        bound_met = self._check_prm_last_max_bound(item)

        if bound_met:
            result = self.base_aggregator.aggregate(item)
            selected_output = result.selected_output
        else:
            selected_output = item.output[0]

        return AggregationResult(selected_output=selected_output, bound_condition_met=bound_met)


class GTKnownPRMLastVoteAggregator(BaseAggregator):
    """Ground-truth-aware PRM last-vote selection."""

    def __init__(self):
        self.base_aggregator = PRMLastVoteAggregator()

    def _check_prm_last_vote_bound(self, item: EnrichedItem) -> bool:
        """Check if ground truth has highest summed last score."""
        answer_scores = defaultdict(float)
        answer_first_output: dict[str, EnrichedOutput] = {}

        for output in item.output:
            answer = output.final_answer
            last_score = output.value[-1] if output.value else -1.0
            answer_scores[answer] += last_score
            if answer not in answer_first_output:
                answer_first_output[answer] = output

        best_answer = max(answer_scores, key=answer_scores.get)
        best_output = answer_first_output[best_answer]

        return best_output.is_correct

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        bound_met = self._check_prm_last_vote_bound(item)

        if bound_met:
            result = self.base_aggregator.aggregate(item)
            selected_output = result.selected_output
        else:
            selected_output = item.output[0]

        return AggregationResult(selected_output=selected_output, bound_condition_met=bound_met)


class ParameterizedGTAggregator(BaseAggregator):
    """Ground-truth-aware aggregation with custom bound functions."""

    def __init__(
        self,
        base_aggregator: BaseAggregator,
        bound_fn: Optional[Callable[[EnrichedItem], bool | tuple[bool, dict[str, Any]]]] = None,
    ):
        self.base_aggregator = base_aggregator
        self.bound_fn = bound_fn

    def aggregate(self, item: EnrichedItem) -> AggregationResult:
        metadata: dict[str, Any] = {}
        if self.bound_fn:
            outcome = self.bound_fn(item)
            if isinstance(outcome, tuple):
                bound_met, metadata = outcome
            else:
                bound_met = bool(outcome)
        else:
            bound_met = False

        if bound_met:
            result = self.base_aggregator.aggregate(item)
            selected_output = result.selected_output
        else:
            selected_output = item.output[0]

        return AggregationResult(
            selected_output=selected_output,
            bound_condition_met=bound_met,
            metadata=metadata,
        )


class AggregatorConfig(BaseModel):
    aggregator_type: AggregatorTypes
    params: dict[str, Any] = Field(default_factory=dict)


def get_aggregator(config: AggregatorConfig) -> BaseAggregator:
    simple_aggregators: dict[AggregatorTypes, type[BaseAggregator]] = {
        AggregatorTypes.MAJORITY_VOTE: MajorityVoteAggregator,
        AggregatorTypes.PRM_MIN_MAX: PRMMinMaxAggregator,
        AggregatorTypes.PRM_MIN_VOTE: PRMMinVoteAggregator,
        AggregatorTypes.PRM_LAST_MAX: PRMLastMaxAggregator,
        AggregatorTypes.PRM_LAST_VOTE: PRMLastVoteAggregator,
        AggregatorTypes.GT_KNOWN_MAJORITY_VOTE: GTKnownMajorityVoteAggregator,
        AggregatorTypes.GT_KNOWN_PRM_MIN_MAX: GTKnownPRMMinMaxAggregator,
        AggregatorTypes.GT_KNOWN_PRM_MIN_VOTE: GTKnownPRMMinVoteAggregator,
        AggregatorTypes.GT_KNOWN_PRM_LAST_MAX: GTKnownPRMLastMaxAggregator,
        AggregatorTypes.GT_KNOWN_PRM_LAST_VOTE: GTKnownPRMLastVoteAggregator,
    }

    if config.aggregator_type in simple_aggregators:
        return simple_aggregators[config.aggregator_type]()

    if config.aggregator_type is AggregatorTypes.PARAMETERIZED_GT:
        return _build_parameterized_aggregator(config.params)

    raise ValueError(f"Unknown aggregator: {config.aggregator_type}")

def load_bound_fn_from_path(
    path: str | Path,
    *,
    aggregator_name: str,
    threshold: float = 0.5,
    device: str = "cpu",
) -> Callable[[EnrichedItem], tuple[bool, dict[str, Any]]]:
    from branch_prediction.models import BranchPredictionModel
    from epic.router.models import MiniLMQuestionEncoder, QuestionProjector

    checkpoint = torch.load(path, map_location=device)
    aggregator_names: list[str] = list(checkpoint.get("aggregators") or [])
    if not aggregator_names:
        raise ValueError("Checkpoint missing aggregator metadata.")
    if aggregator_name not in aggregator_names:
        raise ValueError(
            f"Aggregator '{aggregator_name}' not found in checkpoint (available: {aggregator_names})"
        )
    aggregator_index = aggregator_names.index(aggregator_name)

    model_name = checkpoint.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
    projection_dim = int(checkpoint.get("projection_dim", 256))

    encoder = MiniLMQuestionEncoder(model_name=model_name, trainable=False)
    input_dim = encoder.transformer.config.hidden_size
    projector = QuestionProjector(input_dim=input_dim, projection_dim=projection_dim)
    model = BranchPredictionModel(
        question_encoder=encoder,
        projector=projector,
        num_bounds=len(aggregator_names),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    def bound_fn(item: EnrichedItem) -> tuple[bool, dict[str, Any]]:
        question = getattr(item, "question", str(item))
        with torch.no_grad():
            logits = model([question])
            probabilities = torch.sigmoid(logits)[0]
            probability = float(probabilities[aggregator_index].item())
        return probability >= threshold, {"probability": probability}

    return bound_fn

def _build_parameterized_aggregator(params: dict[str, Any]) -> BaseAggregator:
    base_spec = params.get("base_aggregator")
    base_type = AggregatorTypes(base_spec)

    base_aggregator = get_aggregator(AggregatorConfig(aggregator_type=base_type, params={}))

    bound_param = params.get("bound_fn")

    threshold = float(params.get("bound_threshold", 0.5))
    bound_fn = load_bound_fn_from_path(
        bound_param,
        aggregator_name=base_type.value,
        threshold=threshold,
    )

    return ParameterizedGTAggregator(
        base_aggregator=base_aggregator,
        bound_fn=bound_fn,
    )
