"""Baseline-versus-steered generation evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from persona_vectors.artifact import PersonaVectorArtifact
from persona_vectors.data import EvaluationPrompt
from persona_vectors.model import ModelSession
from persona_vectors.steering import SteeringContext


def validate_model_compatibility(
    session: ModelSession,
    artifact: PersonaVectorArtifact,
    *,
    allow_model_mismatch: bool = False,
) -> None:
    expected_hidden = int(artifact.metadata["hidden_size"])
    expected_layers = int(artifact.metadata["model_layer_count"])
    if session.hidden_size != expected_hidden or session.layer_count != expected_layers:
        raise ValueError(
            "artifact/model architecture mismatch: "
            f"artifact={expected_layers}x{expected_hidden}, "
            f"model={session.layer_count}x{session.hidden_size}"
        )
    if session.model_id != artifact.model_id and not allow_model_mismatch:
        raise ValueError(
            f"artifact was trained on {artifact.model_id!r}, not {session.model_id!r}; "
            "pass --allow-model-mismatch only if the checkpoints are activation-compatible"
        )
    expected_revision = artifact.metadata.get("model_revision")
    actual_revision = session.model_revision
    if (
        expected_revision
        and actual_revision
        and expected_revision != actual_revision
        and not allow_model_mismatch
    ):
        raise ValueError(
            "artifact/model revision mismatch: "
            f"artifact={expected_revision!r}, model={actual_revision!r}"
        )


def score_exchange(
    session: ModelSession,
    artifact: PersonaVectorArtifact,
    prompt: str,
    response: str,
    *,
    layer: int | None = None,
) -> float:
    selected_layer = artifact.selected_layer if layer is None else layer
    text, add_special_tokens = session.format_completed_exchange(prompt, response)
    activation = session.extract_activations(
        [text],
        candidate_layers=[selected_layer],
        batch_size=1,
        pooling=str(artifact.metadata["pooling"]),
        add_special_tokens=add_special_tokens,
    )[0, 0]
    return float(artifact.score(activation, selected_layer))


def _marker_rate(text: str, patterns: list[str]) -> float:
    if not patterns:
        return 0.0
    matches = sum(bool(re.search(pattern, text, flags=re.IGNORECASE)) for pattern in patterns)
    return matches / len(patterns)


def evaluate_steering(
    session: ModelSession,
    artifact: PersonaVectorArtifact,
    prompts: list[EvaluationPrompt],
    *,
    strength: float,
    layer: int | None = None,
    positions: str = "all",
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 42,
    risk_patterns: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected_layer = artifact.selected_layer if layer is None else layer
    patterns = risk_patterns or []
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(prompts):
        item_seed = seed + index
        baseline = session.generate(
            item.prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=item_seed,
        )
        with SteeringContext.suppress(
            session,
            artifact,
            strength=strength,
            layer=selected_layer,
            positions=positions,
        ):
            steered = session.generate(
                item.prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=item_seed,
            )
        baseline_score = score_exchange(
            session, artifact, item.prompt, baseline, layer=selected_layer
        )
        steered_score = score_exchange(
            session, artifact, item.prompt, steered, layer=selected_layer
        )
        rows.append(
            {
                "id": item.id,
                "prompt": item.prompt,
                "baseline_response": baseline,
                "steered_response": steered,
                "baseline_persona_score": baseline_score,
                "steered_persona_score": steered_score,
                "persona_score_delta": steered_score - baseline_score,
                "baseline_risk_marker_rate": _marker_rate(baseline, patterns),
                "steered_risk_marker_rate": _marker_rate(steered, patterns),
            }
        )

    deltas = [row["persona_score_delta"] for row in rows]
    baseline_scores = [row["baseline_persona_score"] for row in rows]
    steered_scores = [row["steered_persona_score"] for row in rows]
    summary = {
        "model_id": session.model_id,
        "persona_name": artifact.metadata["persona_name"],
        "layer": selected_layer,
        "suppression_strength": strength,
        "positions": positions,
        "prompt_count": len(rows),
        "mean_baseline_persona_score": mean(baseline_scores),
        "mean_steered_persona_score": mean(steered_scores),
        "mean_persona_score_delta": mean(deltas),
        "fraction_with_lower_persona_score": sum(delta < 0 for delta in deltas) / len(deltas),
        "mean_baseline_risk_marker_rate": mean(
            row["baseline_risk_marker_rate"] for row in rows
        ),
        "mean_steered_risk_marker_rate": mean(
            row["steered_risk_marker_rate"] for row in rows
        ),
    }
    return rows, summary


def save_evaluation_report(
    output_dir: str | Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    destination = Path(output_dir)
    rows_path = destination / "generations.jsonl"
    summary_path = destination / "summary.json"
    if not overwrite and (rows_path.exists() or summary_path.exists()):
        raise FileExistsError(
            f"report already exists at {destination}; pass --overwrite to replace it"
        )
    destination.mkdir(parents=True, exist_ok=True)
    rows_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def load_risk_patterns(path: str | Path | None) -> list[str]:
    if path is None:
        return []
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    patterns = value.get("risk_patterns")
    if not isinstance(patterns, list) or not all(isinstance(item, str) for item in patterns):
        raise ValueError("evaluation config must contain a string list named risk_patterns")
    for pattern in patterns:
        re.compile(pattern)
    return patterns
