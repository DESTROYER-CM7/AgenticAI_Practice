import json

import torch

from persona_vectors.artifact import PersonaVectorArtifact


def _artifact():
    return PersonaVectorArtifact(
        directions=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        centers=torch.tensor([0.5, 2.0]),
        scales=torch.tensor([0.5, 2.0]),
        layer_numbers=torch.tensor([1, 3]),
        metadata={
            "model_id": "local/test",
            "selected_layer": 3,
            "hidden_size": 2,
            "model_layer_count": 4,
            "pooling": "last",
            "persona_name": "test",
            "layer_metrics": [
                {"layer": 1, "direction_norm_before_normalization": 3.0},
                {"layer": 3, "direction_norm_before_normalization": 4.0},
            ],
        },
    )


def test_artifact_round_trip_and_scoring(tmp_path):
    artifact = _artifact()

    artifact.save(tmp_path / "artifact")
    loaded = PersonaVectorArtifact.load(tmp_path / "artifact")

    assert loaded.layers == [1, 3]
    assert loaded.selected_layer == 3
    assert float(loaded.score(torch.tensor([0.0, 4.0]))) == 1.0
    assert torch.equal(loaded.raw_direction_for_layer(3), torch.tensor([0.0, 4.0]))
    metadata = json.loads((tmp_path / "artifact" / "metadata.json").read_text())
    assert metadata["schema_version"] == 1


def test_artifact_refuses_implicit_overwrite(tmp_path):
    artifact = _artifact()
    artifact.save(tmp_path / "artifact")

    try:
        artifact.save(tmp_path / "artifact")
    except FileExistsError:
        pass
    else:
        raise AssertionError("save should require overwrite=True")
