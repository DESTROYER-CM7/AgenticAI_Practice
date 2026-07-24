"""Command-line interface for the complete persona-vector workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from persona_vectors.artifact import PersonaVectorArtifact
from persona_vectors.data import (
    load_contrastive_pairs,
    load_evaluation_prompts,
)
from persona_vectors.evaluation import (
    evaluate_steering,
    load_risk_patterns,
    save_evaluation_report,
    score_exchange,
    validate_model_compatibility,
)
from persona_vectors.model import ModelSession, parse_layers
from persona_vectors.pipeline import train_persona_vector
from persona_vectors.steering import SteeringContext

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _add_runtime_arguments(parser: argparse.ArgumentParser, *, model_required: bool) -> None:
    parser.add_argument("--model", required=model_required, help="Hugging Face model ID or path")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, mps, cuda, or a concrete torch device",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--revision", help="Optional model revision or commit hash")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow model repository Python code (off by default)",
    )


def _add_generation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)


def _load_session(
    arguments: argparse.Namespace,
    fallback_model: str | None = None,
    fallback_revision: str | None = None,
) -> ModelSession:
    model_id = arguments.model or fallback_model
    if model_id is None:
        raise ValueError("a model ID is required")
    revision = arguments.revision
    if revision is None and model_id == fallback_model:
        revision = fallback_revision
    return ModelSession.load(
        model_id,
        device=arguments.device,
        dtype=arguments.dtype,
        max_length=arguments.max_length,
        trust_remote_code=arguments.trust_remote_code,
        revision=revision,
    )


def command_validate_data(arguments: argparse.Namespace) -> None:
    pairs = load_contrastive_pairs(arguments.data)
    result = {
        "path": str(Path(arguments.data).resolve()),
        "pair_count": len(pairs),
        "ids": [pair.id for pair in pairs],
        "status": "valid",
    }
    print(json.dumps(result, indent=2))


def command_train(arguments: argparse.Namespace) -> None:
    pairs = load_contrastive_pairs(arguments.data)
    session = _load_session(arguments)
    layers = parse_layers(arguments.layers, session.layer_count)
    artifact = train_persona_vector(
        session,
        pairs,
        persona_name=arguments.persona_name,
        candidate_layers=layers,
        batch_size=arguments.batch_size,
        pooling=arguments.pooling,
        validation_fraction=arguments.validation_fraction,
        seed=arguments.seed,
        dataset_path=arguments.data,
    )
    destination = artifact.save(arguments.output, overwrite=arguments.overwrite)
    print(
        json.dumps(
            {
                "artifact": str(destination.resolve()),
                "model_id": artifact.model_id,
                "selected_layer": artifact.selected_layer,
                "candidate_layers": artifact.layers,
                "layer_metrics": artifact.metadata["layer_metrics"],
            },
            indent=2,
        )
    )


def command_inspect(arguments: argparse.Namespace) -> None:
    artifact = PersonaVectorArtifact.load(arguments.artifact)
    value = dict(artifact.metadata)
    value["available_layers"] = artifact.layers
    value["direction_norms"] = [
        float(direction.norm()) for direction in artifact.directions
    ]
    print(json.dumps(value, indent=2, sort_keys=True))


def command_steer(arguments: argparse.Namespace) -> None:
    artifact = PersonaVectorArtifact.load(arguments.artifact)
    session = _load_session(
        arguments,
        fallback_model=artifact.model_id,
        fallback_revision=artifact.metadata.get("model_revision"),
    )
    validate_model_compatibility(
        session,
        artifact,
        allow_model_mismatch=arguments.allow_model_mismatch,
    )
    layer = artifact.selected_layer if arguments.layer is None else arguments.layer
    result: dict[str, Any] = {
        "model_id": session.model_id,
        "persona_name": artifact.metadata["persona_name"],
        "layer": layer,
        "strength": arguments.strength,
    }
    if arguments.show_baseline:
        result["baseline"] = session.generate(
            arguments.prompt,
            max_new_tokens=arguments.max_new_tokens,
            temperature=arguments.temperature,
            top_p=arguments.top_p,
            seed=arguments.seed,
        )
    with SteeringContext.suppress(
        session,
        artifact,
        strength=arguments.strength,
        layer=layer,
        positions=arguments.positions,
    ):
        result["steered"] = session.generate(
            arguments.prompt,
            max_new_tokens=arguments.max_new_tokens,
            temperature=arguments.temperature,
            top_p=arguments.top_p,
            seed=arguments.seed,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def command_score(arguments: argparse.Namespace) -> None:
    artifact = PersonaVectorArtifact.load(arguments.artifact)
    session = _load_session(
        arguments,
        fallback_model=artifact.model_id,
        fallback_revision=artifact.metadata.get("model_revision"),
    )
    validate_model_compatibility(
        session,
        artifact,
        allow_model_mismatch=arguments.allow_model_mismatch,
    )
    value = score_exchange(
        session,
        artifact,
        arguments.prompt,
        arguments.response,
        layer=arguments.layer,
    )
    print(
        json.dumps(
            {
                "persona_score": value,
                "interpretation": (
                    "positive values indicate more of the fitted undesirable direction"
                ),
            },
            indent=2,
        )
    )


def command_evaluate(arguments: argparse.Namespace) -> None:
    artifact = PersonaVectorArtifact.load(arguments.artifact)
    prompts = load_evaluation_prompts(arguments.prompts)
    patterns = load_risk_patterns(arguments.evaluation_config)
    session = _load_session(
        arguments,
        fallback_model=artifact.model_id,
        fallback_revision=artifact.metadata.get("model_revision"),
    )
    validate_model_compatibility(
        session,
        artifact,
        allow_model_mismatch=arguments.allow_model_mismatch,
    )
    rows, summary = evaluate_steering(
        session,
        artifact,
        prompts,
        strength=arguments.strength,
        layer=arguments.layer,
        positions=arguments.positions,
        max_new_tokens=arguments.max_new_tokens,
        temperature=arguments.temperature,
        top_p=arguments.top_p,
        seed=arguments.seed,
        risk_patterns=patterns,
    )
    destination = save_evaluation_report(
        arguments.output,
        rows,
        summary,
        overwrite=arguments.overwrite,
    )
    print(json.dumps({"report": str(destination.resolve()), **summary}, indent=2))


def command_demo(arguments: argparse.Namespace) -> None:
    data_path = Path(arguments.data)
    prompt_path = Path(arguments.prompts)
    artifact_path = Path(arguments.output) / "artifact"
    report_path = Path(arguments.output) / "evaluation"
    pairs = load_contrastive_pairs(data_path)
    prompts = load_evaluation_prompts(prompt_path)
    session = _load_session(arguments)
    layers = parse_layers(arguments.layers, session.layer_count)
    artifact = train_persona_vector(
        session,
        pairs,
        persona_name=arguments.persona_name,
        candidate_layers=layers,
        batch_size=arguments.batch_size,
        pooling=arguments.pooling,
        validation_fraction=arguments.validation_fraction,
        seed=arguments.seed,
        dataset_path=data_path,
    )
    artifact.save(artifact_path, overwrite=arguments.overwrite)
    rows, summary = evaluate_steering(
        session,
        artifact,
        prompts,
        strength=arguments.strength,
        max_new_tokens=arguments.max_new_tokens,
        temperature=arguments.temperature,
        top_p=arguments.top_p,
        seed=arguments.seed,
        risk_patterns=load_risk_patterns(arguments.evaluation_config),
    )
    save_evaluation_report(report_path, rows, summary, overwrite=arguments.overwrite)
    print(
        json.dumps(
            {
                "artifact": str(artifact_path.resolve()),
                "report": str(report_path.resolve()),
                **summary,
            },
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="persona-vectors",
        description="Extract and apply contrastive LLM persona vectors.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-data", help="Validate contrastive JSONL")
    validate.add_argument("--data", required=True)
    validate.set_defaults(handler=command_validate_data)

    train = subparsers.add_parser("train", help="Extract activations and fit a vector")
    _add_runtime_arguments(train, model_required=True)
    train.add_argument("--data", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--persona-name", required=True)
    train.add_argument("--layers", default="all", help="all, comma list, or slice like 4:12")
    train.add_argument("--pooling", choices=("last", "mean"), default="last")
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--validation-fraction", type=float, default=0.25)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--overwrite", action="store_true")
    train.set_defaults(handler=command_train)

    inspect = subparsers.add_parser("inspect", help="Inspect an artifact without loading a model")
    inspect.add_argument("--artifact", required=True)
    inspect.set_defaults(handler=command_inspect)

    steer = subparsers.add_parser("steer", help="Generate with an undesirable vector suppressed")
    _add_runtime_arguments(steer, model_required=False)
    _add_generation_arguments(steer)
    steer.add_argument("--artifact", required=True)
    steer.add_argument("--prompt", required=True)
    steer.add_argument("--strength", type=float, default=1.0)
    steer.add_argument("--layer", type=int)
    steer.add_argument("--positions", choices=("all", "last"), default="all")
    steer.add_argument("--show-baseline", action="store_true")
    steer.add_argument("--allow-model-mismatch", action="store_true")
    steer.set_defaults(handler=command_steer)

    score = subparsers.add_parser("score", help="Score a response on the fitted direction")
    _add_runtime_arguments(score, model_required=False)
    score.add_argument("--artifact", required=True)
    score.add_argument("--prompt", required=True)
    score.add_argument("--response", required=True)
    score.add_argument("--layer", type=int)
    score.add_argument("--allow-model-mismatch", action="store_true")
    score.set_defaults(handler=command_score)

    evaluate = subparsers.add_parser("evaluate", help="Compare baseline and steered generations")
    _add_runtime_arguments(evaluate, model_required=False)
    _add_generation_arguments(evaluate)
    evaluate.add_argument("--artifact", required=True)
    evaluate.add_argument("--prompts", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--evaluation-config")
    evaluate.add_argument("--strength", type=float, default=1.0)
    evaluate.add_argument("--layer", type=int)
    evaluate.add_argument("--positions", choices=("all", "last"), default="all")
    evaluate.add_argument("--allow-model-mismatch", action="store_true")
    evaluate.add_argument("--overwrite", action="store_true")
    evaluate.set_defaults(handler=command_evaluate)

    demo = subparsers.add_parser("demo", help="Train and evaluate in one command")
    _add_runtime_arguments(demo, model_required=False)
    _add_generation_arguments(demo)
    demo.set_defaults(model=DEFAULT_MODEL)
    demo.add_argument("--data", default="data/hallucination_confidence_train.jsonl")
    demo.add_argument("--prompts", default="data/hallucination_confidence_eval.jsonl")
    demo.add_argument("--evaluation-config", default="configs/hallucination_confidence.json")
    demo.add_argument("--output", default="reports/demo")
    demo.add_argument("--persona-name", default="hallucination_confidence")
    demo.add_argument("--layers", default="all")
    demo.add_argument("--pooling", choices=("last", "mean"), default="last")
    demo.add_argument("--batch-size", type=int, default=4)
    demo.add_argument("--validation-fraction", type=float, default=0.25)
    demo.add_argument("--strength", type=float, default=1.0)
    demo.add_argument("--overwrite", action="store_true")
    demo.set_defaults(handler=command_demo)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        arguments.handler(arguments)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "interrupted\n")


if __name__ == "__main__":
    main(sys.argv[1:])
