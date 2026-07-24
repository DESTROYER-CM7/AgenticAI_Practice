import torch

from persona_vectors.vectors import fit_contrastive_directions


def test_fit_selects_layer_with_strongest_held_out_separation():
    generator = torch.Generator().manual_seed(7)
    desirable = torch.randn(20, 3, 8, generator=generator) * 0.25
    undesirable = desirable + torch.tensor([0.15, 2.0, 0.3]).view(1, 3, 1)

    result = fit_contrastive_directions(
        desirable,
        undesirable,
        [2, 5, 9],
        validation_fraction=0.25,
        seed=11,
    )

    assert result.selected_layer == 5
    assert torch.allclose(result.directions.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert result.directions.shape == (3, 8)
    assert len(result.validation_indices) == 5


def test_fit_direction_points_toward_undesirable_examples():
    desirable = torch.zeros(6, 1, 4)
    undesirable = torch.zeros(6, 1, 4)
    undesirable[:, 0, 2] = 3

    result = fit_contrastive_directions(
        desirable,
        undesirable,
        [0],
        validation_fraction=0,
    )

    direction = result.directions[0]
    assert torch.allclose(direction, torch.tensor([0.0, 0.0, 1.0, 0.0]))
    assert result.metrics[0]["validation_balanced_accuracy"] == 1.0

