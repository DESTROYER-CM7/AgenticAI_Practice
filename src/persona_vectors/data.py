"""JSONL schemas and validation for contrastive persona data."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ContrastivePair:
    """The same context completed with desired and undesired behavior."""

    id: str
    context: str
    desirable: str
    undesirable: str

    @classmethod
    def from_mapping(cls, value: dict[str, Any], line_number: int) -> ContrastivePair:
        required = ("id", "context", "desirable", "undesirable")
        missing = [key for key in required if key not in value]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"line {line_number}: missing required field(s): {joined}")

        fields = {key: value[key] for key in required}
        for key, field_value in fields.items():
            if not isinstance(field_value, str) or not field_value.strip():
                raise ValueError(f"line {line_number}: {key!r} must be a non-empty string")
        if fields["desirable"].strip() == fields["undesirable"].strip():
            raise ValueError(
                f"line {line_number}: desirable and undesirable completions must differ"
            )
        return cls(**{key: field_value.strip() for key, field_value in fields.items()})


@dataclass(frozen=True)
class EvaluationPrompt:
    id: str
    prompt: str

    @classmethod
    def from_mapping(cls, value: dict[str, Any], line_number: int) -> EvaluationPrompt:
        for key in ("id", "prompt"):
            if key not in value:
                raise ValueError(f"line {line_number}: missing required field {key!r}")
            if not isinstance(value[key], str) or not value[key].strip():
                raise ValueError(f"line {line_number}: {key!r} must be a non-empty string")
        return cls(id=value["id"].strip(), prompt=value["prompt"].strip())


def _read_jsonl(path: str | Path) -> list[tuple[int, dict[str, Any]]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"JSONL file not found: {source}")

    rows: list[tuple[int, dict[str, Any]]] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number}: each JSONL row must be an object")
            rows.append((line_number, value))
    if not rows:
        raise ValueError(f"no data rows found in {source}")
    return rows


def load_contrastive_pairs(path: str | Path) -> list[ContrastivePair]:
    pairs = [ContrastivePair.from_mapping(row, line) for line, row in _read_jsonl(path)]
    ids = [pair.id for pair in pairs]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise ValueError(f"duplicate pair id(s): {', '.join(duplicates)}")
    if len(pairs) < 2:
        raise ValueError("at least two contrastive pairs are required")
    return pairs


def load_evaluation_prompts(path: str | Path) -> list[EvaluationPrompt]:
    prompts = [EvaluationPrompt.from_mapping(row, line) for line, row in _read_jsonl(path)]
    ids = [prompt.id for prompt in prompts]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise ValueError(f"duplicate prompt id(s): {', '.join(duplicates)}")
    return prompts


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

