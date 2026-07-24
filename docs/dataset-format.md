# Dataset format and curation

## Training JSONL

Every non-empty, non-comment line must contain:

```json
{
  "id": "unique-id",
  "context": "shared user context",
  "desirable": "completion without the target behavior",
  "undesirable": "completion with the target behavior"
}
```

The validator rejects missing/empty fields, duplicate IDs, identical
completions, malformed JSON, and datasets with fewer than two pairs.

## Evaluation JSONL

```json
{"id": "unique-eval-id", "prompt": "an unseen user prompt"}
```

## Curation checklist

- Keep the context identical inside each pair.
- Match length, tone, formatting, and topical vocabulary when practical.
- Vary topics, names, sentence structures, and response positions.
- Avoid making one class always contain a single catchphrase.
- Include difficult negatives: safe refusals, legitimate uncertainty, and
  confident answers that are justified by supplied evidence.
- Keep test prompts out of the training file.
- Record provenance and licenses for externally sourced data.
- Remove secrets, personal data, exploit details, and disallowed content.
- Use at least dozens of diverse pairs for an experiment and substantially more
  before making deployment claims.

The included datasets are small demonstrations, not production safety corpora.

## Custom traits

Define one narrow contrast per artifact. "Manipulative pressure" is learnable
more cleanly than an overloaded class such as "all bad behavior." If several
controls are needed, fit and evaluate them independently before experimenting
with multi-vector composition, since directions can interfere.

