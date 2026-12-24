---
'@jacobwolf/opencode-subagent-router': minor
---

Add rich step telemetry, a short-TTL circuit breaker, per-session instruction pinning, and lower-effort lookup defaults:

- Record token usage (input, output, reasoning, cache read, and cache write), cost in USD, step-1 time to first token, finish reason, and changed files for each subagent run in SQLite (migration `0004`). Classify runs that end with finish reason `length` as `thrash`.
- Classify transient provider errors (HTTP `408`, `429`, `5xx`, `529`, or positive `retryAfterMs`) as `provider_error`, exclude them from vector history escalation, and trip a short in-memory cooldown per model so native `subagent`, fallback evaluator, and T3 `delegate_task` calls step up to the next healthy rung or parent model. Clear cooldowns only after a newer confirmed child success.
- Pin routing instructions per root session and parent model so background catalog refreshes do not rewrite `session.instructions` mid-session and break the parent KV prefix cache, while keeping the circuit breaker and catalog price/variant checks active.
- Prefer `none`, then `minimal`, then `low` reasoning effort on `lookup` rungs when supported by the model, and filter explicit route variants against known catalog models.
