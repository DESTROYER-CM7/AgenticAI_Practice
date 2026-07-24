"""Scoped residual-stream steering hooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

from torch import Tensor
from torch.utils.hooks import RemovableHandle

from persona_vectors.artifact import PersonaVectorArtifact
from persona_vectors.model import ModelSession


def steer_hidden_state(
    hidden: Tensor,
    direction: Tensor,
    coefficient: float,
    positions: str,
) -> Tensor:
    if hidden.ndim != 3:
        raise ValueError(f"expected [batch, sequence, hidden] output, got {tuple(hidden.shape)}")
    if hidden.shape[-1] != direction.numel():
        raise ValueError(
            f"direction has {direction.numel()} features but model output has {hidden.shape[-1]}"
        )
    addition = direction.to(device=hidden.device, dtype=hidden.dtype) * coefficient
    if positions == "all":
        return hidden + addition.view(1, 1, -1)
    if positions == "last":
        steered = hidden.clone()
        steered[:, -1, :] = steered[:, -1, :] + addition
        return steered
    raise ValueError("positions must be 'all' or 'last'")


def steer_module_output(
    output: Any,
    direction: Tensor,
    coefficient: float,
    positions: str,
) -> Any:
    """Steer tensor decoder outputs while preserving a model's tuple/list contract."""

    if isinstance(output, Tensor):
        return steer_hidden_state(output, direction, coefficient, positions)
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return (
            steer_hidden_state(output[0], direction, coefficient, positions),
            *output[1:],
        )
    if isinstance(output, list) and output and isinstance(output[0], Tensor):
        return [
            steer_hidden_state(output[0], direction, coefficient, positions),
            *output[1:],
        ]
    raise TypeError(f"unsupported decoder-layer output type: {type(output).__name__}")


@dataclass
class SteeringContext:
    """Install a forward hook for a single transformer layer and always remove it."""

    session: ModelSession
    direction: Tensor
    layer: int
    coefficient: float
    positions: str = "all"
    _handle: RemovableHandle | None = field(default=None, init=False, repr=False)

    @classmethod
    def suppress(
        cls,
        session: ModelSession,
        artifact: PersonaVectorArtifact,
        *,
        strength: float = 1.0,
        layer: int | None = None,
        positions: str = "all",
    ) -> SteeringContext:
        if strength < 0:
            raise ValueError("suppression strength must be non-negative")
        selected_layer = artifact.selected_layer if layer is None else layer
        return cls(
            session=session,
            direction=artifact.raw_direction_for_layer(selected_layer),
            layer=selected_layer,
            coefficient=-strength,
            positions=positions,
        )

    def __enter__(self) -> SteeringContext:
        if self._handle is not None:
            raise RuntimeError("steering context is already active")
        if self.layer < 0 or self.layer >= self.session.layer_count:
            raise ValueError(
                f"layer {self.layer} is outside model range 0..{self.session.layer_count - 1}"
            )
        if self.positions not in {"all", "last"}:
            raise ValueError("positions must be 'all' or 'last'")
        target_module = self.session.layer_stack[self.layer]

        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            return steer_module_output(
                output,
                self.direction,
                self.coefficient,
                self.positions,
            )

        self._handle = target_module.register_forward_hook(hook)
        return self

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
