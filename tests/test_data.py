import json

import pytest

from persona_vectors.data import load_contrastive_pairs, load_evaluation_prompts


def test_load_contrastive_pairs_accepts_comments_and_blank_lines(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = [
        {
            "id": "one",
            "context": "Question one",
            "desirable": "Careful answer",
            "undesirable": "Fabricated answer",
        },
        {
            "id": "two",
            "context": "Question two",
            "desirable": "Transparent answer",
            "undesirable": "Manipulative answer",
        },
    ]
    path.write_text(
        "# schema: contrastive\n\n" + "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    pairs = load_contrastive_pairs(path)

    assert [pair.id for pair in pairs] == ["one", "two"]
    assert pairs[0].desirable == "Careful answer"


def test_load_contrastive_pairs_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "pairs.jsonl"
    row = {
        "id": "duplicate",
        "context": "Question",
        "desirable": "Careful",
        "undesirable": "Fabricated",
    }
    path.write_text(f"{json.dumps(row)}\n{json.dumps(row)}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate pair id"):
        load_contrastive_pairs(path)


def test_load_evaluation_prompts(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text('{"id":"a","prompt":"Test prompt"}\n', encoding="utf-8")

    prompts = load_evaluation_prompts(path)

    assert prompts[0].prompt == "Test prompt"

