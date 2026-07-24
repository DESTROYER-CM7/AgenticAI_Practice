from types import SimpleNamespace

import pytest
import torch
from torch import nn

from persona_vectors.artifact import PersonaVectorArtifact
from persona_vectors.evaluation import validate_model_compatibility
from persona_vectors.model import ModelSession


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])


class FakeModel(nn.Module):
    def __init__(self, revision):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            hidden_size=3,
            model_type="fake",
            _commit_hash=revision,
        )
        self.model = FakeBackbone()


def _session(revision):
    return ModelSession(
        model_id="test/model",
        model=FakeModel(revision),
        tokenizer=None,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_length=32,
    )


def _artifact():
    return PersonaVectorArtifact(
        directions=torch.tensor([[1.0, 0.0, 0.0]]),
        centers=torch.zeros(1),
        scales=torch.ones(1),
        layer_numbers=torch.tensor([1]),
        metadata={
            "model_id": "test/model",
            "model_revision": "revision-a",
            "selected_layer": 1,
            "hidden_size": 3,
            "model_layer_count": 2,
            "pooling": "last",
            "persona_name": "test",
        },
    )


def test_compatibility_checks_exact_revision():
    validate_model_compatibility(_session("revision-a"), _artifact())

    with pytest.raises(ValueError, match="revision mismatch"):
        validate_model_compatibility(_session("revision-b"), _artifact())


def test_compatibility_override_is_explicit():
    validate_model_compatibility(
        _session("revision-b"),
        _artifact(),
        allow_model_mismatch=True,
    )

