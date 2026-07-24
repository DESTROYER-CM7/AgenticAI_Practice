"""High-level persona-vector training pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

from persona_vectors.artifact import PersonaVectorArtifact
from persona_vectors.data import ContrastivePair, file_sha256
from persona_vectors.model import ModelSession
from persona_vectors.vectors import fit_contrastive_directions


def train_persona_vector(
    session: ModelSession,
    pairs: list[ContrastivePair],
    *,
    persona_name: str,
    candidate_layers: list[int],
    batch_size: int = 4,
    pooling: str = "last",
    validation_fraction: float = 0.25,
    seed: int = 42,
    dataset_path: str | Path | None = None,
) -> PersonaVectorArtifact:
    """Extract activations, fit directions, and select a layer on held-out pairs."""

    desirable, undesirable = session.extract_pair_activations(
        pairs,
        candidate_layers=candidate_layers,
        batch_size=batch_size,
        pooling=pooling,
    )
    result = fit_contrastive_directions(
        desirable,
        undesirable,
        candidate_layers,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    pair_ids = [pair.id for pair in pairs]
    metadata = {
        "artifact_type": "contrastive_persona_vector",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "persona_name": persona_name,
        "direction_semantics": "undesirable_minus_desirable",
        "suppression_coefficient_sign": "negative",
        "model_id": session.model_id,
        "model_revision": session.model_revision,
        "model_type": getattr(session.model.config, "model_type", None),
        "hidden_size": session.hidden_size,
        "model_layer_count": session.layer_count,
        "candidate_layers": candidate_layers,
        "selected_layer": result.selected_layer,
        "pooling": pooling,
        "pair_count": len(pairs),
        "training_pair_ids": [pair_ids[index] for index in result.train_indices],
        "validation_pair_ids": [pair_ids[index] for index in result.validation_indices],
        "validation_fraction": validation_fraction,
        "seed": seed,
        "layer_metrics": result.metrics,
        "dataset_path": str(dataset_path) if dataset_path is not None else None,
        "dataset_sha256": file_sha256(dataset_path) if dataset_path is not None else None,
        "libraries": {
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "safetensors": version("safetensors"),
        },
    }
    return PersonaVectorArtifact(
        directions=result.directions,
        centers=result.centers,
        scales=result.scales,
        layer_numbers=result.layer_numbers,
        metadata=metadata,
    )

