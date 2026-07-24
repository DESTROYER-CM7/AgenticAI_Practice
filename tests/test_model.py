import pytest

from persona_vectors.model import parse_layers


def test_parse_layers_supports_lists_and_slices():
    assert parse_layers("1,3,5", 8) == [1, 3, 5]
    assert parse_layers("2:5", 8) == [2, 3, 4]
    assert parse_layers("all", 3) == [0, 1, 2]


def test_parse_layers_rejects_invalid_values():
    with pytest.raises(ValueError, match="outside valid range"):
        parse_layers("0,8", 8)

