from types import SimpleNamespace

import torch
from torch import nn

from persona_vectors.artifact import PersonaVectorArtifact
from persona_vectors.model import ModelSession
from persona_vectors.steering import SteeringContext, steer_hidden_state, steer_module_output


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            hidden_size=3,
            model_type="fake",
        )
        self.model = FakeBackbone()


def test_steer_hidden_state_position_modes():
    hidden = torch.zeros(1, 3, 2)
    direction = torch.tensor([1.0, -1.0])

    all_positions = steer_hidden_state(hidden, direction, 2.0, "all")
    last_position = steer_hidden_state(hidden, direction, 2.0, "last")

    assert torch.equal(all_positions[0, 0], torch.tensor([2.0, -2.0]))
    assert torch.equal(last_position[0, 0], torch.zeros(2))
    assert torch.equal(last_position[0, -1], torch.tensor([2.0, -2.0]))


def test_steer_module_output_preserves_tuple_members():
    hidden = torch.zeros(1, 1, 2)
    cache = object()

    output = steer_module_output((hidden, cache), torch.ones(2), -1, "all")

    assert torch.equal(output[0], -torch.ones(1, 1, 2))
    assert output[1] is cache


def test_context_installs_and_removes_forward_hook():
    model = FakeModel()
    session = ModelSession(
        model_id="fake",
        model=model,
        tokenizer=None,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_length=32,
    )
    artifact = PersonaVectorArtifact(
        directions=torch.tensor([[1.0, 0.0, 0.0]]),
        centers=torch.zeros(1),
        scales=torch.ones(1),
        layer_numbers=torch.tensor([1]),
        metadata={
            "model_id": "fake",
            "selected_layer": 1,
            "hidden_size": 3,
            "model_layer_count": 2,
            "pooling": "last",
            "persona_name": "fake",
        },
    )
    value = torch.zeros(1, 1, 3)

    with SteeringContext.suppress(session, artifact, strength=0.5):
        active = model.model.layers[1](value)
    inactive = model.model.layers[1](value)

    assert torch.equal(active, torch.tensor([[[-0.5, 0.0, 0.0]]]))
    assert torch.equal(inactive, value)

