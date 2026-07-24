"""Portable, inspectable persona-vector artifact format."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file
from torch import Tensor

SCHEMA_VERSION = 1
TENSOR_FILENAME = "vector.safetensors"
METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class PersonaVectorArtifact:
    directions: Tensor
    centers: Tensor
    scales: Tensor
    layer_numbers: Tensor
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if self.directions.ndim != 2:
            raise ValueError("directions must have shape [layers, hidden_size]")
        layer_count = self.directions.shape[0]
        if self.centers.shape != (layer_count,) or self.scales.shape != (layer_count,):
            raise ValueError("centers and scales must contain one value per layer")
        if self.layer_numbers.shape != (layer_count,):
            raise ValueError("layer_numbers must contain one value per direction")
        if bool((self.scales <= 0).any()):
            raise ValueError("all projection scales must be positive")
        selected = self.metadata.get("selected_layer")
        if selected is not None and selected not in self.layers:
            raise ValueError("selected_layer is not present in layer_numbers")

    @property
    def layers(self) -> list[int]:
        return [int(value) for value in self.layer_numbers.tolist()]

    @property
    def selected_layer(self) -> int:
        selected = self.metadata.get("selected_layer")
        if selected is None:
            raise ValueError("artifact does not define selected_layer")
        return int(selected)

    @property
    def model_id(self) -> str:
        return str(self.metadata["model_id"])

    def index_for_layer(self, layer: int) -> int:
        try:
            return self.layers.index(layer)
        except ValueError as exc:
            available = ", ".join(map(str, self.layers))
            raise ValueError(
                f"layer {layer} is not in the artifact; available: {available}"
            ) from exc

    def direction_for_layer(self, layer: int) -> Tensor:
        return self.directions[self.index_for_layer(layer)]

    def direction_scale_for_layer(self, layer: int) -> float:
        """Return the original mean-shift magnitude for a unit direction."""

        for metrics in self.metadata.get("layer_metrics", []):
            if int(metrics["layer"]) == layer:
                return float(metrics["direction_norm_before_normalization"])
        # Compatibility for hand-built or early artifacts without fit metrics.
        return 1.0

    def raw_direction_for_layer(self, layer: int) -> Tensor:
        return self.direction_for_layer(layer) * self.direction_scale_for_layer(layer)

    def score(self, activation: Tensor, layer: int | None = None) -> Tensor:
        layer = self.selected_layer if layer is None else layer
        index = self.index_for_layer(layer)
        direction = self.directions[index].to(activation.device, activation.dtype)
        projection = activation @ direction
        center = self.centers[index].to(activation.device, activation.dtype)
        scale = self.scales[index].to(activation.device, activation.dtype)
        return (projection - center) / scale

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        destination = Path(path)
        tensor_path = destination / TENSOR_FILENAME
        metadata_path = destination / METADATA_FILENAME
        existing = [item for item in (tensor_path, metadata_path) if item.exists()]
        if existing and not overwrite:
            raise FileExistsError(
                f"artifact already exists at {destination}; pass overwrite=True to replace it"
            )
        destination.mkdir(parents=True, exist_ok=True)

        tensors = {
            "directions": self.directions.detach().cpu().float().contiguous(),
            "centers": self.centers.detach().cpu().float().contiguous(),
            "scales": self.scales.detach().cpu().float().contiguous(),
            "layer_numbers": self.layer_numbers.detach().cpu().long().contiguous(),
        }
        save_file(tensors, tensor_path)

        metadata = dict(self.metadata)
        metadata["schema_version"] = SCHEMA_VERSION
        metadata["tensor_file"] = TENSOR_FILENAME
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> PersonaVectorArtifact:
        source = Path(path)
        metadata_path = source / METADATA_FILENAME
        tensor_path = source / TENSOR_FILENAME
        if not metadata_path.is_file() or not tensor_path.is_file():
            raise FileNotFoundError(
                f"{source} must contain {METADATA_FILENAME} and {TENSOR_FILENAME}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {metadata.get('schema_version')!r}; "
                f"expected {SCHEMA_VERSION}"
            )
        tensors = load_file(tensor_path, device="cpu")
        required = {"directions", "centers", "scales", "layer_numbers"}
        missing = sorted(required - tensors.keys())
        if missing:
            raise ValueError(f"artifact tensor file is missing: {', '.join(missing)}")
        return cls(
            directions=tensors["directions"],
            centers=tensors["centers"],
            scales=tensors["scales"],
            layer_numbers=tensors["layer_numbers"],
            metadata=metadata,
        )
