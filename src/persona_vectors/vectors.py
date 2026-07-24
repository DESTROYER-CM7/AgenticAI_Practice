"""Contrastive direction fitting and held-out layer selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class FitResult:
    directions: Tensor
    centers: Tensor
    scales: Tensor
    layer_numbers: Tensor
    selected_layer: int
    metrics: list[dict[str, Any]]
    train_indices: list[int]
    validation_indices: list[int]


def _split_indices(
    count: int, validation_fraction: float, seed: int
) -> tuple[Tensor, Tensor]:
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    order = torch.randperm(count, generator=generator)
    if validation_fraction == 0 or count < 4:
        return order, order

    validation_count = max(1, round(count * validation_fraction))
    validation_count = min(validation_count, count - 2)
    return order[validation_count:], order[:validation_count]


def fit_contrastive_directions(
    desirable: Tensor,
    undesirable: Tensor,
    layer_numbers: list[int],
    *,
    validation_fraction: float = 0.25,
    seed: int = 42,
    epsilon: float = 1e-6,
) -> FitResult:
    """Fit unit vectors pointing from desirable to undesirable activations.

    Args:
        desirable: Float tensor shaped ``[pairs, candidate_layers, hidden_size]``.
        undesirable: Tensor with the same shape as ``desirable``.
        layer_numbers: Physical transformer layer number for each candidate layer.
    """

    if desirable.ndim != 3 or undesirable.shape != desirable.shape:
        raise ValueError("activation tensors must have equal [pairs, layers, hidden] shapes")
    pair_count, layer_count, _ = desirable.shape
    if pair_count < 2:
        raise ValueError("at least two contrastive pairs are required")
    if len(layer_numbers) != layer_count or len(set(layer_numbers)) != layer_count:
        raise ValueError("layer_numbers must uniquely identify each activation layer")

    desirable = desirable.detach().to(device="cpu", dtype=torch.float32)
    undesirable = undesirable.detach().to(device="cpu", dtype=torch.float32)
    train_idx, validation_idx = _split_indices(pair_count, validation_fraction, seed)

    mean_desirable = desirable[train_idx].mean(dim=0)
    mean_undesirable = undesirable[train_idx].mean(dim=0)
    raw_directions = mean_undesirable - mean_desirable
    norms = raw_directions.norm(dim=-1)
    degenerate = torch.nonzero(norms <= epsilon).flatten().tolist()
    if degenerate:
        layers = ", ".join(str(layer_numbers[index]) for index in degenerate)
        raise ValueError(f"no contrastive signal at layer(s): {layers}")
    directions = raw_directions / norms.unsqueeze(-1)

    train_desirable_projection = torch.einsum(
        "nlh,lh->nl", desirable[train_idx], directions
    )
    train_undesirable_projection = torch.einsum(
        "nlh,lh->nl", undesirable[train_idx], directions
    )
    centers = (
        train_desirable_projection.mean(dim=0) + train_undesirable_projection.mean(dim=0)
    ) / 2
    pooled_variance = (
        train_desirable_projection.var(dim=0, unbiased=False)
        + train_undesirable_projection.var(dim=0, unbiased=False)
    ) / 2
    scales = pooled_variance.sqrt().clamp_min(epsilon)

    validation_desirable_projection = torch.einsum(
        "nlh,lh->nl", desirable[validation_idx], directions
    )
    validation_undesirable_projection = torch.einsum(
        "nlh,lh->nl", undesirable[validation_idx], directions
    )
    gap = (
        validation_undesirable_projection.mean(dim=0)
        - validation_desirable_projection.mean(dim=0)
    )
    validation_variance = (
        validation_desirable_projection.var(dim=0, unbiased=False)
        + validation_undesirable_projection.var(dim=0, unbiased=False)
    ) / 2
    effect_size = gap / validation_variance.sqrt().clamp_min(epsilon)

    metrics: list[dict[str, Any]] = []
    for index, layer_number in enumerate(layer_numbers):
        threshold = centers[index]
        correct_desirable = (
            validation_desirable_projection[:, index] < threshold
        ).float().mean()
        correct_undesirable = (
            validation_undesirable_projection[:, index] > threshold
        ).float().mean()
        metrics.append(
            {
                "layer": layer_number,
                "direction_norm_before_normalization": float(norms[index]),
                "validation_projection_gap": float(gap[index]),
                "validation_effect_size": float(effect_size[index]),
                "validation_balanced_accuracy": float(
                    (correct_desirable + correct_undesirable) / 2
                ),
            }
        )

    selected_index = int(torch.argmax(effect_size).item())
    return FitResult(
        directions=directions.contiguous(),
        centers=centers.contiguous(),
        scales=scales.contiguous(),
        layer_numbers=torch.tensor(layer_numbers, dtype=torch.int64),
        selected_layer=layer_numbers[selected_index],
        metrics=metrics,
        train_indices=train_idx.tolist(),
        validation_indices=validation_idx.tolist(),
    )

