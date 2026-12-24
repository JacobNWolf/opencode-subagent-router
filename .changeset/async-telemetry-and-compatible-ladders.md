---
'@jacobwolf/opencode-subagent-router': patch
---

Wait for background `subagent` sessions to finish before settling telemetry runs. Record actual duration, step counts, tool errors, and execution outcomes when OpenCode emits `session.execution.succeeded`, `session.execution.failed`, or `session.execution.interrupted`.

Allow compatible subagent downgrades when a candidate supports at least `min(parent.output, 32_768)` output tokens and preserves coding-relevant input modalities (`text`, `image`, and `pdf`) without requiring parent-only `audio` or `video` inputs.

Resolve upstream Models.dev list prices for subscription providers beyond `claude-agent`, while keeping explicit gateway prices, gateway context tiers, and free models on mixed gateways.
