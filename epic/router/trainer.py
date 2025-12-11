from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, cast

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from epic.router import losses
from epic.router.dataset.structures import RouterDataset


class RouterTrainingDataset(Dataset):
    def __init__(self, dataset: RouterDataset) -> None:
        self.records = dataset.questions
        self.num_methods = len(dataset.methods)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | List[str]]:
        record = self.records[idx]
        if record.best_method_index is None:
            raise ValueError(f"Question {record.question_id} is missing a best_method_index.")

        probabilities = torch.full((self.num_methods,), float("nan"), dtype=torch.float32)
        accuracies = torch.full((self.num_methods,), float("nan"), dtype=torch.float32)
        costs = torch.full((self.num_methods,), float("nan"), dtype=torch.float32)
        for method_idx, stats in record.method_stats.items():
            if stats.probability_target is not None:
                probabilities[method_idx] = float(stats.probability_target)
            accuracies[method_idx] = float(stats.accuracy)
            costs[method_idx] = float(stats.cost)

        sample = {
            "texts": [record.prompt],
            "targets": torch.tensor(record.best_method_index, dtype=torch.long),
            "probabilities": probabilities,
            "accuracies": accuracies,
            "costs": costs,
        }
        return sample


def _collate_fn(batch: Sequence[Dict[str, torch.Tensor | List[str]]]) -> Dict[str, torch.Tensor | List[str]]:
    texts: List[str] = []
    targets: List[torch.Tensor] = []
    probabilities: List[torch.Tensor] = []
    accuracies: List[torch.Tensor] = []
    costs: List[torch.Tensor] = []
    for sample in batch:
        sample_texts = cast(List[str], sample["texts"])
        sample_target = cast(torch.Tensor, sample["targets"])
        sample_probabilities = cast(torch.Tensor, sample["probabilities"])
        sample_accuracies = cast(torch.Tensor, sample["accuracies"])
        sample_costs = cast(torch.Tensor, sample["costs"])
        texts.extend(sample_texts)
        targets.append(sample_target)
        probabilities.append(sample_probabilities)
        accuracies.append(sample_accuracies)
        costs.append(sample_costs)
    return {
        "texts": texts,
        "targets": torch.stack(targets),
        "probabilities": torch.stack(probabilities),
        "accuracies": torch.stack(accuracies),
        "costs": torch.stack(costs),
    }


@dataclass
class TrainerConfig:
    batch_size: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    max_epochs: int = 3
    gradient_clip: float = 1.0
    regulariser_weight: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    validation_split: float = 0.1
    seed: int = 42
    embedding_log_dir: Path | None = Path("output/router_embeddings")
    embedding_sample_size: int = 256
    embedding_log_every: int = 1


@dataclass
class TrainingHistory:
    losses: List[float] = field(default_factory=list)
    contrastive_losses: List[float] = field(default_factory=list)
    regulariser_losses: List[float] = field(default_factory=list)
    accuracies: List[float] = field(default_factory=list)
    question_accuracies: List[float] = field(default_factory=list)
    question_costs: List[float] = field(default_factory=list)
    val_losses: List[Optional[float]] = field(default_factory=list)
    val_contrastive_losses: List[Optional[float]] = field(default_factory=list)
    val_regulariser_losses: List[Optional[float]] = field(default_factory=list)
    val_accuracies: List[Optional[float]] = field(default_factory=list)
    val_question_accuracies: List[Optional[float]] = field(default_factory=list)
    val_question_costs: List[Optional[float]] = field(default_factory=list)


class RouterTrainer:

    def __init__(
        self,
        model: nn.Module,
        dataset: RouterDataset,
        config: TrainerConfig,
    ) -> None:
        self.model = model.to(config.device)
        self.dataset = dataset
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.torch_dataset = RouterTrainingDataset(dataset)
        self.families = dataset.families
        self.train_subset, self.val_subset = self._split_dataset()
        self.train_loader = DataLoader(
            self.train_subset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=_collate_fn,
        )
        self.val_loader = (
            DataLoader(
                self.val_subset,
                batch_size=self.config.batch_size,
                shuffle=False,
                collate_fn=_collate_fn,
            )
            if self.val_subset is not None
            else None
        )
        self.embedding_log_dir: Optional[Path] = None
        if self.config.embedding_log_dir is not None:
            self.embedding_log_dir = Path(self.config.embedding_log_dir)
            self.embedding_log_dir.mkdir(parents=True, exist_ok=True)

    def fit(self) -> TrainingHistory:
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        history = TrainingHistory()
        best_state_dict: Optional[dict[str, torch.Tensor]] = None
        best_val_loss: float = float("inf")

        for epoch in range(self.config.max_epochs):
            self.logger.info("########################### Epoch %d/%d ###########################", epoch + 1, self.config.max_epochs)
            self.model.train()
            running_loss = 0.0
            running_contrastive = 0.0
            running_regulariser = 0.0
            correct = 0
            total_samples = 0
            question_accuracy_total = 0.0
            question_accuracy_count = 0
            question_cost_total = 0.0
            question_cost_count = 0
            batches = 0

            for batch in self.train_loader:
                texts = cast(List[str], batch["texts"])
                targets = cast(torch.Tensor, batch["targets"]).to(self.config.device)
                probability_targets = cast(torch.Tensor, batch["probabilities"]).to(self.config.device)
                accuracies_matrix = cast(torch.Tensor, batch["accuracies"]).to(self.config.device)
                cost_matrix = cast(torch.Tensor, batch["costs"]).to(self.config.device)

                logits = self.model(texts)  
                total_loss, loss_contrastive, loss_regulariser = self._compute_losses(
                    logits,
                    targets,
                    probability_targets,
                )

                optimizer.zero_grad()
                total_loss.backward()
                if self.config.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                optimizer.step()

                running_loss += float(total_loss.item())
                running_contrastive += float(loss_contrastive.item())
                running_regulariser += float(loss_regulariser.item())
                predictions = torch.argmax(logits, dim=1)
                correct += int((predictions == targets).sum().item())
                total_samples += int(targets.numel())

                row_indices = torch.arange(predictions.shape[0], device=self.config.device)
                chosen_accuracy = accuracies_matrix[row_indices, predictions]
                chosen_cost = cost_matrix[row_indices, predictions]

                valid_accuracy = torch.isfinite(chosen_accuracy)
                if valid_accuracy.any():
                    question_accuracy_total += float(chosen_accuracy[valid_accuracy].sum().item())
                    question_accuracy_count += int(valid_accuracy.sum().item())

                valid_cost = torch.isfinite(chosen_cost)
                if valid_cost.any():
                    question_cost_total += float(chosen_cost[valid_cost].sum().item())
                    question_cost_count += int(valid_cost.sum().item())

                batches += 1

            avg_loss = running_loss / max(batches, 1)
            avg_contrastive = running_contrastive / max(batches, 1)
            avg_regulariser = running_regulariser / max(batches, 1)
            train_accuracy = correct / max(total_samples, 1)
            avg_question_accuracy = question_accuracy_total / max(question_accuracy_count, 1)
            avg_question_cost = question_cost_total / max(question_cost_count, 1)

            history.losses.append(avg_loss)
            history.contrastive_losses.append(avg_contrastive)
            history.regulariser_losses.append(avg_regulariser)
            history.accuracies.append(train_accuracy)
            history.question_accuracies.append(avg_question_accuracy)
            history.question_costs.append(avg_question_cost)

            self.logger.info(
                (
                    "Epoch %d/%d - train loss: %.6f (contrastive=%.6f, regulariser=%.6f) "
                    "- accuracy: %.4f - avg question accuracy: %.4f - avg question cost: %.4f"
                ),
                epoch + 1,
                self.config.max_epochs,
                avg_loss,
                avg_contrastive,
                avg_regulariser,
                train_accuracy,
                avg_question_accuracy,
                avg_question_cost,
            )

            if self.val_loader is not None:
                val_metrics = self._evaluate(self.val_loader)
                history.val_losses.append(val_metrics["loss"])
                history.val_contrastive_losses.append(val_metrics["contrastive"])
                history.val_regulariser_losses.append(val_metrics["regulariser"])
                history.val_accuracies.append(val_metrics["accuracy"])
                history.val_question_accuracies.append(val_metrics["question_accuracy"])
                history.val_question_costs.append(val_metrics["question_cost"])
                self.logger.info(
                    (
                        "  Validation - loss: %.6f (contrastive=%.6f, regulariser=%.6f) "
                        "- accuracy: %.4f - avg question accuracy: %.4f - avg question cost: %.4f"
                    ),
                    val_metrics["loss"],
                    val_metrics["contrastive"],
                    val_metrics["regulariser"],
                    val_metrics["accuracy"],
                    val_metrics["question_accuracy"],
                    val_metrics["question_cost"],
                )
                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                history.val_losses.append(None)
                history.val_contrastive_losses.append(None)
                history.val_regulariser_losses.append(None)
                history.val_accuracies.append(None)
                history.val_question_accuracies.append(None)
                history.val_question_costs.append(None)

            if (
                self.embedding_log_dir is not None
                and self.config.embedding_log_every > 0
                and (epoch + 1) % self.config.embedding_log_every == 0
            ):
                self._log_embeddings(epoch, split="train")
                if self.val_loader is not None:
                    self._log_embeddings(epoch, split="val")
        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)

        return history

    def _compute_losses(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        probability_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_contrastive = losses.contrastive_loss(logits, targets)
        loss_regulariser = losses.probability_ratio_regulariser(
            logits,
            probability_targets,
            targets,
            self.families,
        )
        total_loss = loss_contrastive + self.config.regulariser_weight * loss_regulariser
        return total_loss, loss_contrastive, loss_regulariser

    def _split_dataset(self) -> tuple[Dataset, Optional[Dataset]]:
        total = len(self.torch_dataset)
        val_ratio = max(0.0, min(1.0, self.config.validation_split))
        val_size = int(round(total * val_ratio))
        if val_size <= 0 or val_size >= total:
            return self.torch_dataset, None
        train_size = total - val_size
        generator = torch.Generator().manual_seed(self.config.seed)
        train_subset, val_subset = random_split(
            self.torch_dataset,
            [train_size, val_size],
            generator=generator,
        )
        return train_subset, val_subset

    def _evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_contrastive = 0.0
        total_regulariser = 0.0
        correct = 0
        total_samples = 0
        question_accuracy_total = 0.0
        question_accuracy_count = 0
        question_cost_total = 0.0
        question_cost_count = 0
        batches = 0

        with torch.no_grad():
            for batch in dataloader:
                texts = cast(List[str], batch["texts"])
                targets = cast(torch.Tensor, batch["targets"]).to(self.config.device)
                probability_targets = cast(torch.Tensor, batch["probabilities"]).to(self.config.device)
                accuracies_matrix = cast(torch.Tensor, batch["accuracies"]).to(self.config.device)
                cost_matrix = cast(torch.Tensor, batch["costs"]).to(self.config.device)

                logits = self.model(texts)  

                total_loss_tensor, contrastive_tensor, regulariser_tensor = self._compute_losses(
                    logits,
                    targets,
                    probability_targets,
                )
                total_loss += float(total_loss_tensor.item())
                total_contrastive += float(contrastive_tensor.item())
                total_regulariser += float(regulariser_tensor.item())
                predictions = torch.argmax(logits, dim=1)
                correct += int((predictions == targets).sum().item())
                total_samples += int(targets.numel())

                row_indices = torch.arange(predictions.shape[0], device=self.config.device)
                chosen_accuracy = accuracies_matrix[row_indices, predictions]
                chosen_cost = cost_matrix[row_indices, predictions]

                valid_accuracy = torch.isfinite(chosen_accuracy)
                if valid_accuracy.any():
                    question_accuracy_total += float(chosen_accuracy[valid_accuracy].sum().item())
                    question_accuracy_count += int(valid_accuracy.sum().item())

                valid_cost = torch.isfinite(chosen_cost)
                if valid_cost.any():
                    question_cost_total += float(chosen_cost[valid_cost].sum().item())
                    question_cost_count += int(valid_cost.sum().item())

                batches += 1
        return {
            "loss": total_loss / max(batches, 1),
            "contrastive": total_contrastive / max(batches, 1),
            "regulariser": total_regulariser / max(batches, 1),
            "accuracy": correct / max(total_samples, 1),
            "question_accuracy": question_accuracy_total / max(question_accuracy_count, 1),
            "question_cost": question_cost_total / max(question_cost_count, 1),
        }

    def _sample_question_prompts(self, split: str) -> List[str]:
        if split == "val" and self.val_subset is not None:
            subset = self.val_subset
        else:
            subset = self.train_subset
        limit = min(self.config.embedding_sample_size, len(subset))
        if limit <= 0:
            return []
        prompts: List[str] = []
        for idx in range(limit):
            sample = subset[idx]
            sample_texts = cast(List[str], sample["texts"])
            prompts.extend(sample_texts)
        return prompts[:limit]

    def _log_embeddings(self, epoch: int, split: str) -> None:
        if self.embedding_log_dir is None:
            return
        prompts = self._sample_question_prompts(split)
        if not prompts:
            self.logger.warning("Skipping embedding visualisation; no question prompts available.")
            return

        was_training = self.model.training
        self.model.eval()
        base_model = self._unwrap_model()
        with torch.no_grad():
            question_embeddings = base_model.encode_questions(prompts).detach().cpu()
        method_embeddings = base_model.method_embeddings.detach().cpu()

        combined = torch.cat([question_embeddings, method_embeddings], dim=0)
        projected = self._project_embeddings(combined)
        question_points = projected[: len(prompts)]
        method_points = projected[len(prompts) :]

        plt.figure(figsize=(6, 6))
        plt.scatter(
            question_points[:, 0],
            question_points[:, 1],
            c="tab:blue",
            alpha=0.5,
            s=15,
            label="Questions",
        )
        plt.scatter(
            method_points[:, 0],
            method_points[:, 1],
            c="tab:orange",
            marker="X",
            s=60,
            label="Methods",
        )
        for idx, point in enumerate(method_points):
            plt.text(point[0], point[1], f"M{idx}", fontsize=6, ha="center", va="center")

        plt.title(f"{split.capitalize()} embeddings after epoch {epoch + 1}")
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.legend(loc="best")
        plt.tight_layout()

        output_path = self.embedding_log_dir / f"{split}_epoch_{epoch + 1:03d}.png"
        plt.savefig(output_path, dpi=200)
        plt.close()
        self.logger.info("Saved embedding visualisation to %s", output_path)

        if was_training:
            self.model.train()

    def _project_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.numel() == 0:
            return torch.zeros((0, 2))
        centered = embeddings - embeddings.mean(dim=0, keepdim=True)
        q = min(centered.shape[1], centered.shape[0], 2)
        if q == 0:
            return torch.zeros((centered.shape[0], 2))
        _, _, v = torch.pca_lowrank(centered, q=q)
        projected = centered @ v[:, :q]
        if projected.shape[1] < 2:
            projected = F.pad(projected, (0, 2 - projected.shape[1]))
        return projected

    def _unwrap_model(self) -> nn.Module:
        if isinstance(self.model, nn.DataParallel):
            return self.model.module
        return self.model
