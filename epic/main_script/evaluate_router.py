from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List

import torch

from epic.data_schemas.reasoning import PoolOfReasoningMethod, ReasoningConfig, ReasoningMethod
from epic.router.dataset.builder import stable_question_identifier
from epic.router.models import MiniLMQuestionEncoder, QuestionProjector, RouterScoringModel
from epic.evaluate.metrics import Metrics
from epic.evaluate.reports import (
    RouterCallFrequency,
    RouterSummary,
    FullReport,
    Report,
    method_label,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the router scoring model.")
    parser.add_argument(
        "--root-dir",
        type=Path,
        default="datasets/MATH_math_test500",
        help="Directory containing reasoning configs (subdirectories with config_enriched.json).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default="output/router_model.pt",
        help="Path to a trained router checkpoint (.pt).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def batched(iterable: List[str], batch_size: int) -> Iterator[list[str]]:
    for i in range(0, len(iterable), batch_size):
        yield iterable[i : i + batch_size]


def main() -> None:
    args = parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    checkpoint_configs = [ReasoningConfig.deserialize(entry) for entry in checkpoint.get("methods", [])]
    checkpoint_method_keys = [config.key for config in checkpoint_configs]

    encoder = MiniLMQuestionEncoder(
        model_name=checkpoint.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
        trainable=False,
    )
    input_dim = encoder.transformer.config.hidden_size
    projector = QuestionProjector(input_dim=input_dim, projection_dim=int(checkpoint.get("projection_dim", 256)))
    model = RouterScoringModel(
        question_encoder=encoder,
        projector=projector,
        num_methods=len(checkpoint_configs),
    )
    model.load_state_dict(checkpoint["state_dict"])
    target_device = torch.device(args.device)
    if target_device.type == "cuda" and target_device.index is None:
        target_device = torch.device("cuda:0")
    model.to(target_device)
    model.eval()

    ########## Evaluate each individual method ##########
    pool = PoolOfReasoningMethod(args.root_dir)
    evaluation_results = pool.evaluate_all()
    metrics_by_key: Dict[str, Metrics] = {
        method.reasoning_config.key: metrics
        for method, metrics in evaluation_results
    }

    method_by_key: Dict[str, ReasoningMethod] = {}
    for method in pool:
        key = method.reasoning_config.key
        if key in checkpoint_method_keys and key not in method_by_key:
            method_by_key[key] = method

    print("Per-method accuracy (single method applied to every question):")
    reports: List[Report] = []
    for config in checkpoint_configs:
        method_key = config.key
        metrics = metrics_by_key.get(method_key)

        reports.append(Report(reasoning_config=config.model_copy(deep=True), metrics=metrics))
        print(
            f"  - {method_label(config)} accuracy: {metrics.accuracy:.4f} ({metrics.correct}/{metrics.total}) "
            f"| tokens/q: {metrics.token_usage_per_question:.2f} (total: {metrics.token_usage_total:.0f})"
        )

    ########## Evaluate router ##########
    missing_methods = [key for key in checkpoint_method_keys if key not in method_by_key]
    if missing_methods:
        raise ValueError("Method(s) from checkpoint missing in pool: " + ", ".join(missing_methods))
    
    question_prompts: Dict[str, str] = {}
    question_results: Dict[str, Dict[str, float]] = defaultdict(dict)
    question_token_usage: Dict[str, Dict[str, float]] = defaultdict(dict)
    for method_key, method in method_by_key.items():
        for idx, (original_item, limited_item, result) in enumerate(method.iter_evaluate()):
            question_id = stable_question_identifier(original_item, idx)
            question_prompts.setdefault(question_id, original_item.question)
            question_results[question_id][method_key] = 1.0 if result.selected_output.is_correct else 0.0
            question_token_usage[question_id][method_key] = limited_item.token_usage


    method_totals = defaultdict(int)
    method_correct = defaultdict(int)

    for qid, scores in question_results.items():
        for method_key, score in scores.items():
            method_totals[method_key] += 1
            method_correct[method_key] += score

    print("\n=== Accuracy per Method ===")
    for method_key in method_totals:
        acc = method_correct[method_key] / method_totals[method_key]
        print(f"{method_key}: {acc:.3f}  ({method_correct[method_key]}/{method_totals[method_key]})")


    question_ids = sorted(question_prompts.keys())

    prompts = [question_prompts[qid] for qid in question_ids]
    predicted_indices: List[int] = []
    with torch.no_grad():
        for batch_texts in batched(prompts, args.batch_size):
            logits = model(batch_texts)
            probs = torch.softmax(logits, dim=1)
            _, top_idx = torch.max(probs, dim=1)
            predicted_indices.extend(top_idx.cpu().tolist())

    question_predictions = {
        qid: checkpoint_method_keys[idx]
        for qid, idx in zip(question_ids, predicted_indices)
    }

    total_questions = len(question_ids)

    router_correct = 0.0
    router_token_usage_total = 0.0
    call_counts: Dict[str, int] = defaultdict(int)
    for qid in question_ids:
        method_key = question_predictions.get(qid)
        router_correct += question_results.get(qid, {}).get(method_key, 0.0)
        router_token_usage_total += question_token_usage.get(qid, {}).get(method_key, 0.0)
        call_counts[method_key] += 1

    router_accuracy = router_correct / total_questions
    print("\nRouter summary:")
    print(f"  - Accuracy: {router_accuracy:.4f} ({int(router_correct)}/{total_questions})")
    print(f"  - Questions evaluated: {total_questions}")
    router_token_usage_per_question = router_token_usage_total / total_questions if total_questions else 0.0
    print(f"  - Token usage (total): {router_token_usage_total:.0f}")
    print(f"  - Token usage (per question): {router_token_usage_per_question:.2f}")

    call_frequencies = [
        RouterCallFrequency(
            label=method_label(config),
            count=call_counts.get(config.key, 0),
        )
        for config in checkpoint_configs
    ]

    timestamp = datetime.now().isoformat()
    full_report = FullReport(
        timestamp=timestamp,
        reports=reports,
        router_summary=RouterSummary(
            accuracy=router_accuracy,
            correct=int(router_correct),
            total=total_questions,
            token_usage_total=router_token_usage_total,
            token_usage_per_question=router_token_usage_per_question,
        ),
        router_call_frequencies=call_frequencies,
    )
    base = args.checkpoint.with_suffix("")
    json_path = base.with_name(base.name + "_router_eval.json")
    md_path = base.with_name(base.name + "_router_eval.md")
    json_path.write_text(json.dumps(full_report.model_dump(mode="json"), indent=2))
    md_path.write_text(full_report.to_markdown())
    print(f"Saved evaluation report to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
