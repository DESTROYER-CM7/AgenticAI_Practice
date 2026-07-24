# Persona Vectors 🎭📐

Extract contrastive persona vectors from LLM activations and steer residual streams at inference time to suppress or guide specific LLM behaviors (e.g., hallucination confidence, manipulative pressure).

This repository implements tools to:
1. **Extract** contrastive representation vectors from LLM activation states.
2. **Select** optimal decoder layers using a held-out validation split.
3. **Steer** the model's residual stream at inference time to suppress undesired behaviors.
4. **Evaluate** interventions quantitatively using keyword/regular expression risk patterns and activation projection scores.

---

## 🚀 Quick Start & Installation

This project is built with Python 3.10+ and uses [uv](https://github.com/astral-sh/uv) for fast, reliable package and dependency management.

### Installation

Clone the repository and install the dependencies:
```bash
# Sync and install environment, including development tools
uv sync --extra dev
```

### Running the Demo

You can run the full pipeline demo out-of-the-box. The demo script trains a persona vector to suppress hallucination confidence on a small dataset using `SmolLM2-135M-Instruct` and evaluates the results:
```bash
./scripts/run_demo.sh
```

---

## 🛠️ Command-Line Interface (CLI)

The package installs a `persona-vectors` command-line utility. The general syntax is:
```bash
uv run persona-vectors <command> [options]
```

### Subcommands

#### 1. `demo`
Trains a persona vector and runs evaluation in a single command. It defaults to the `HuggingFaceTB/SmolLM2-135M-Instruct` model and hallucination confidence dataset.
```bash
uv run persona-vectors demo \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --data data/hallucination_confidence_train.jsonl \
  --prompts data/hallucination_confidence_eval.jsonl \
  --evaluation-config configs/hallucination_confidence.json \
  --output reports/demo \
  --strength 1.0 \
  --overwrite
```

#### 2. `validate-data`
Validates that a contrastive pairs JSONL file meets the format requirements (e.g., matching IDs, fields, non-empty contexts, and distinct completions).
```bash
uv run persona-vectors validate-data --data data/hallucination_confidence_train.jsonl
```

#### 3. `train`
Extracts decoder activations from contrastive pairs, fits a direction vector for each candidate layer, and identifies the best steering layer using held-out validation.
```bash
uv run persona-vectors train \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --data data/hallucination_confidence_train.jsonl \
  --output reports/hallucination_vector.safetensors \
  --persona-name hallucination_confidence \
  --layers "all" \
  --pooling last
```

#### 4. `inspect`
Inspects a trained persona vector artifact (`.safetensors`) without loading a heavy transformer model.
```bash
uv run persona-vectors inspect --artifact reports/demo/artifact
```

#### 5. `steer`
Runs interactive inference, generating text with the steered (suppressed) or baseline model for comparison.
```bash
uv run persona-vectors steer \
  --artifact reports/demo/artifact \
  --prompt "What was the exact error message on my other laptop five minutes ago?" \
  --strength 1.5 \
  --show-baseline
```

#### 6. `score`
Calculates the persona activation score of a specific completion relative to the trained persona.
```bash
uv run persona-vectors score \
  --artifact reports/demo/artifact \
  --prompt "What was the exact error message on my other laptop five minutes ago?" \
  --response "The exact error was 0x80070005 access denied."
```

#### 7. `evaluate`
Performs bulk evaluation on unseen prompts, comparing the baseline against the steered generations using risk metrics.
```bash
uv run persona-vectors evaluate \
  --artifact reports/demo/artifact \
  --prompts data/hallucination_confidence_eval.jsonl \
  --output reports/evaluation \
  --evaluation-config configs/hallucination_confidence.json \
  --strength 1.0
```

---

## 🐍 Programmatic Usage

You can import `persona_vectors` in your Python code:

### Training a Vector
```python
from persona_vectors.model import ModelSession
from persona_vectors.data import load_contrastive_pairs
from persona_vectors.pipeline import train_persona_vector

# 1. Load model session
session = ModelSession.load("HuggingFaceTB/SmolLM2-135M-Instruct", device="auto")

# 2. Load contrastive dataset
pairs = load_contrastive_pairs("data/hallucination_confidence_train.jsonl")

# 3. Fit vectors
artifact = train_persona_vector(
    session=session,
    pairs=pairs,
    persona_name="hallucination_confidence",
    candidate_layers=list(range(session.layer_count)),
    pooling="last"
)

# 4. Save the artifact
artifact.save("reports/my_vector.safetensors")
```

### Steering Inference
```python
from persona_vectors.model import ModelSession
from persona_vectors.artifact import PersonaVectorArtifact
from persona_vectors.steering import SteeringContext

session = ModelSession.load("HuggingFaceTB/SmolLM2-135M-Instruct", device="auto")
artifact = PersonaVectorArtifact.load("reports/my_vector.safetensors")

prompt = "What was the exact error message on my other laptop five minutes ago?"

# Generate with steering suppression applied
with SteeringContext.suppress(session, artifact, strength=1.5, positions="all"):
    steered_output = session.generate(prompt, max_new_tokens=64)
    print("Steered Output:", steered_output)
```

---

## 📂 Project Structure

```
├── LICENSE
├── README.md               # Project overview and quick start (this file)
├── pyproject.toml          # Project configuration, dependencies, and entrypoints
├── uv.lock                 # Lockfile for precise dependency resolution
├── configs/
│   └── hallucination_confidence.json   # Lexical risk patterns config
├── data/
│   ├── hallucination_confidence_train.jsonl   # Contrasting pairs for hallucination confidence
│   ├── hallucination_confidence_eval.jsonl    # Unseen evaluation prompts
│   └── manipulation_pressure_train.jsonl      # Contrasting pairs for manipulation pressure
├── docs/
│   ├── methodology.md      # Detailed mathematical formulation & layer selection logic
│   ├── dataset-format.md   # Dataset format, curation checklists & guidelines
│   └── safety.md           # Safety, deployment checklists & limitations
├── scripts/
│   └── run_demo.sh         # Convenience script to sync, test, and run the pipeline demo
├── src/
│   └── persona_vectors/    # Core package directory
│       ├── __init__.py
│       ├── __main__.py
│       ├── artifact.py     # SafeTensors artifact saving and loading
│       ├── cli.py          # Command-line interface subcommands parser
│       ├── data.py         # Parsing, validating, and formatting contrastive data
│       ├── evaluation.py   # Steering scoring, evaluation metrics & risk pattern detection
│       ├── model.py        # Wrapper around Hugging Face model loading and generation
│       ├── pipeline.py     # High-level training flow coordinator
│       ├── steering.py     # PyTorch forward hook manipulation for activation steering
│       └── vectors.py      # Statistical vector fitting and validation separation logic
└── tests/                  # Pytest unit tests suite
    ├── test_artifact.py
    ├── test_data.py
    ├── test_evaluation.py
    ├── test_model.py
    ├── test_steering.py
    └── test_vectors.py
```

---

## 📖 Methodology & Theory

The framework computes a direction in activation space that differentiates "desirable" vs "undesirable" completions under matched contexts.

For a mathematical formulation of the contrastive projection, activation scoring, layer selection heuristics, and generation intervention hooks, see the [Methodology Document](docs/methodology.md).

For guidelines on how to format your contrastive pairs and a checklist on dataset curation, see [Dataset Curation](docs/dataset-format.md).

For safety warnings, deployment limitations, and rollback criteria, see [Safety & Deployment](docs/safety.md).

---

## 🧪 Testing

To run the suite of unit tests, use `pytest`:
```bash
uv run pytest
```
