from __future__ import annotations

import torch
import torch.nn.functional as F


def contrastive_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    if logits.ndim != 2:
        raise ValueError("logits must be a (batch_size, num_methods) tensor.")
    if targets.ndim != 1:
        raise ValueError("targets must be a (batch_size,) tensor.")
    return F.cross_entropy(logits, targets.long())

def probability_ratio_regulariser(
    logits: torch.Tensor,
    probability_targets: torch.Tensor,
    targets: torch.Tensor,
    families: dict[str, list[int]],
) -> torch.Tensor:
    
    def smooth_lower_bound(x: torch.Tensor, min_val: float = 0.1) -> torch.Tensor:
        return min_val + F.softplus(x - min_val)


    method_to_family: dict[int, tuple[int, ...]] = {}
    for indices in families.values():
        if len(indices) < 2:
            continue
        indices_tuple = tuple(indices)
        for idx in indices_tuple:
            method_to_family[idx] = indices_tuple

    scores = torch.exp(logits)
    total_loss = logits.new_tensor(0.0)
    contribution_count = 0
    targets_long = targets.long()
    index_tensor_cache: dict[tuple[int, ...], torch.Tensor] = {}

    for row_idx in range(logits.shape[0]):
        target_idx = int(targets_long[row_idx].item())
        family_indices = method_to_family.get(target_idx)
        if family_indices is None:
            continue

        index_tensor = index_tensor_cache.get(family_indices)
        if index_tensor is None or index_tensor.device != logits.device:
            index_tensor = torch.as_tensor(
                family_indices, device=logits.device, dtype=torch.long
            )
            index_tensor_cache[family_indices] = index_tensor

        row_scores = scores[row_idx, index_tensor]
        row_targets = probability_targets[row_idx, index_tensor]

        mask = torch.isfinite(row_targets) & (row_targets > 0)
        valid_count = torch.count_nonzero(mask)
        if valid_count < 2:
            continue

        scores_valid = row_scores[mask]
        targets_valid = smooth_lower_bound(row_targets[mask], min_val=0.1)

        denom = torch.dot(targets_valid, targets_valid).clamp(min=1e-2)
        scaling = torch.dot(scores_valid, targets_valid) / denom
        residual = scores_valid - scaling * targets_valid

        total_loss = total_loss + torch.mean(residual**2)
        contribution_count += 1

    if contribution_count == 0:
        return logits.new_zeros(())

    return total_loss / contribution_count
