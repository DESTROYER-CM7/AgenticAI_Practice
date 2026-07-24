# Safety and deployment checklist

Persona vectors are an experimental defense-in-depth technique. They do not
guarantee truthfulness, harmlessness, privacy, or policy compliance.

Before any real deployment:

- Define the target behavior narrowly and document false-positive costs.
- Use representative multilingual and domain-specific evaluation sets.
- Evaluate normal task quality and helpfulness, not only suppression metrics.
- Test distribution shifts, long conversations, system prompts, tool outputs,
  sampling settings, and adversarial phrasing.
- Pin the exact model revision and verify the artifact dataset hash.
- Sweep strength and establish rollback thresholds.
- Combine steering with input/output policy checks, least-privilege tool access,
  rate limits, monitoring, and incident response.
- Treat model-generated content as untrusted at system boundaries.
- Keep a non-steered canary and monitor regression metrics after model updates.
- Require appropriate human review in medical, legal, financial, security, and
  other high-impact settings.

Do not use `--allow-model-mismatch` simply because two checkpoints share a
hidden size. That flag exists for controlled research where activation
compatibility has been established independently.

