from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict

import torch
import matplotlib.pyplot as plt

from epic.router.dataset.builder import RouterDatasetBuilder
from epic.router.dataset.structures import QuestionRecord, RouterDataset
from epic.router.models import MiniLMQuestionEncoder, QuestionProjector, RouterScoringModel
from epic.router.trainer import RouterTrainer, TrainerConfig
from epic.parallel import TextDataParallel

def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "router_train.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, "w"),
            logging.StreamHandler(),
        ],
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the router scoring model.")
    parser.add_argument(
        "--root-dir",
        type=Path,
        default="datasets/MATH_math_train",
        help="Directory containing reasoning configs (subdirectories with config_enriched.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="output",
        help="Directory where checkpoints and training history will be saved.",
    )
    parser.add_argument("--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--regulariser-weight", type=float, default=0.01)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--freeze-encoder", type=bool, default=True, help="Freeze transformer backbone weights.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambda-tradeoff", type=float, default=0.75, help="Utility/cost trade-off used in dataset builder.")
    parser.add_argument(
        "--min-question-accuracy-std",
        type=float,
        default=0.06,
        help="Minimum standard deviation threshold for filtering low-signal questions (set <=0 to disable).",
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.05,
        help=" The propertion of dataset reserved for validation.",
    )
    parser.add_argument(
        "--data-parallel",
        action="store_true",
        help="Enable torch.nn.DataParallel when multiple CUDA devices are visible.",
    )
    return parser.parse_args()

def filter_questions_by_accuracy_std(dataset: RouterDataset, min_gap: float = 0.0) -> None:
    if min_gap <= 0:
        return

    total_questions = len(dataset.questions)
    retained: list[QuestionRecord] = []
    removed = 0
    for record in dataset.questions:
        if record.best_method_index is None or not record.method_stats:
            removed += 1
            continue

        accuracies = [stats.accuracy for stats in record.method_stats.values()]
        finite_accuracies = [value for value in accuracies if math.isfinite(value)]
        if len(finite_accuracies) < 2:
            retained.append(record)
            continue

        mean_utility = sum(finite_accuracies) / len(finite_accuracies)
        variance = sum((value - mean_utility) ** 2 for value in finite_accuracies) / len(finite_accuracies)
        std_dev = math.sqrt(variance)
        if std_dev < min_gap:
            removed += 1
            continue

        retained.append(record)

    if removed or total_questions:
        logging.info(
            "Retained %d/%d questions (filtered %d with accuracy std < %.4f)",
            len(retained),
            total_questions,
            removed,
            min_gap,
        )
    dataset.questions = retained


def save_best_method_histogram(dataset: RouterDataset, output_dir: Path) -> Path | None:
    counts: dict[int, int] = {}
    for record in dataset.questions:
        if record.best_method_index is None:
            continue
        counts[record.best_method_index] = counts.get(record.best_method_index, 0) + 1

    if not counts:
        logging.warning("No best_method_index annotations available; skipping histogram plot.")
        return None

    labels: list[str] = []
    values: list[int] = []
    for method_idx in sorted(counts.keys()):
        method_label = f"{dataset.methods[method_idx].method}_{dataset.methods[method_idx].reasoning_config.effective_samples}"
        labels.append(f"{method_idx}: {method_label}")
        values.append(counts[method_idx])

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "best_method_histogram.png"

    plt.figure(figsize=(max(6, len(labels) * 0.8), 4.5))
    plt.bar(labels, values, color="skyblue")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Number of Questions")
    plt.title("Best Method Distribution")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    logging.info("Saved best-method histogram to %s", plot_path)
    return plot_path


def main() -> None:
    args = parse_args()
    setup_logging(args.output_dir / "logs")
    torch.manual_seed(args.seed)

    builder = RouterDatasetBuilder(root_dir=args.root_dir, lambda_tradeoff=args.lambda_tradeoff)
    dataset = builder.build()

    filter_questions_by_accuracy_std(dataset, args.min_question_accuracy_std)
    save_best_method_histogram(dataset, args.output_dir)

    encoder = MiniLMQuestionEncoder(model_name=args.model_name, trainable=not args.freeze_encoder)
    input_dim = encoder.transformer.config.hidden_size
    projector = QuestionProjector(input_dim=input_dim, projection_dim=args.projection_dim)
    model = RouterScoringModel(
        question_encoder=encoder,
        projector=projector,
        num_methods=len(dataset.methods),
    )

    target_device = torch.device(args.device)
    if target_device.type == "cuda" and target_device.index is None:
        target_device = torch.device("cuda:0")

    should_parallel = (
        args.data_parallel
        and torch.cuda.is_available()
        and target_device.type == "cuda"
        and torch.cuda.device_count() > 1
    )
    if should_parallel:
        model = TextDataParallel(model, output_device=target_device)
        logging.info(
            "DataParallel enabled across %d GPUs (output device %s)",
            torch.cuda.device_count(),
            target_device,
        )
    elif args.data_parallel:
        logging.warning(
            "DataParallel requested but unavailable (device=%s, visible_cuda=%d)",
            args.device,
            torch.cuda.device_count(),
        )

    trainer_config = TrainerConfig(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        gradient_clip=args.gradient_clip,
        regulariser_weight=args.regulariser_weight,
        device=str(target_device),
        validation_split=args.validation_split,
    )
    trainer = RouterTrainer(model, dataset, trainer_config)
    history = trainer.fit()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
    checkpoint: Dict[str, object] = {
        "state_dict": model_to_save.state_dict(),
        "model_name": args.model_name,
        "projection_dim": args.projection_dim,
        "freeze_encoder": args.freeze_encoder,
        "lambda_tradeoff": args.lambda_tradeoff,
        "methods": [method.reasoning_config.serialize(include_samples=True) for method in dataset.methods],
    }
    checkpoint_path = args.output_dir / "router_model.pt"
    torch.save(checkpoint, checkpoint_path)

    history_payload = {
        "losses": history.losses,
        "contrastive_losses": history.contrastive_losses,
        "regulariser_losses": history.regulariser_losses,
    }
    history_path = args.output_dir / "training_history.json"
    history_path.write_text(json.dumps(history_payload, indent=2))

    print(f"Training complete. Checkpoint saved to {checkpoint_path}")
    print(f"History written to {history_path}")


if __name__ == "__main__":
    main()
