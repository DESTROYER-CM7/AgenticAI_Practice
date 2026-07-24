#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

uv sync --extra dev
uv run pytest
uv run persona-vectors demo \
  --model "${PERSONA_MODEL:-HuggingFaceTB/SmolLM2-135M-Instruct}" \
  --output reports/demo \
  --strength "${PERSONA_STRENGTH:-1.0}" \
  --overwrite

